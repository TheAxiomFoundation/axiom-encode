"""Build a protected verification-supervisor execution tree.

The load-bearing guarantee is EMPIRICAL: the provisioned launcher interpreter is
run under a minimal environment and ``/proc/self/maps`` is required to show it
maps its OWN binary from the root-owned runtime, maps NO file from the
(user-writable) source prefix, and pins any mapped ``libpython`` to the runtime —
even under a hostile ``LD_LIBRARY_PATH``. This bounds the launcher interpreter's
own load-time closure; it does NOT assert that every mapping is inside the runtime
(the root-owned system loader and libc legitimately map from ``/lib``, ``/usr/lib``).
The check observes exactly what the loader does (interpreter, every mapped library,
audit hooks, ``$ORIGIN`` expansion) with no dependence on hand-parsed ELF metadata.
The static passes below make that outcome reachable and durable:

* Source prefix: a system/FHS prefix, a prefix outside ``--require-prefix-under``,
  one exceeding the file cap, or one whose tree escapes itself via a symlink is
  refused BEFORE any copy.
* Startup code: AFTER the staged site-packages swap, every entry, file or
  directory, named like a startup carrier is purged anywhere in the tree, with
  names matched in any case (the default macOS file system ignores case, so
  ``PYTHON3.13._PTH`` is honored there): ``.pth``/``._pth``/``.egg-link``/
  ``pyvenv.cfg``/``pybuilddir.txt``/``__editable__*`` and every importable
  ``sitecustomize``/``usercustomize`` form (module, package dir, ``.pyc``,
  extension module). Any ``python3*.zip`` entry, file or directory, directly
  in the runtime's ``lib/``, ``lib64/`` or ``PLATLIBDIR`` directory is purged
  too: that is the stdlib zip slot ``sys.path`` lists first. The purge also
  removes any ``Modules`` entry, in any case, in the prefix root or a library
  directory, and any ``lib`` or ``lib64`` entry inside a library directory:
  some builds take the prefix root as the interpreter's directory, where
  ``Modules/Setup.local`` marks a build tree. The CPython 3.14.0 macOS build
  used for the #2370 checks starts its prefix search in ``lib/``. The
  provisioned interpreter's own directory then keeps only regular files,
  none named ``Modules``. This also covers builds that search beside the
  interpreter, and an interpreter at the prefix root is refused.
  Neither the launcher's ``-I`` (site-enabled) start nor the
  supervisor's ``-I -S`` start therefore meets any of these forms, and the
  supervisor refuses them again in the finished tree (in ``lib/`` and
  ``lib64/`` for the zip slot).
* Run paths: every copied ELF whose ``DT_RPATH``/``DT_RUNPATH`` (read via
  ``patchelf --print-rpath``) escapes the runtime after per-object ``$ORIGIN``
  expansion — requiring both lexical and symlink-resolved containment — is
  repinned to ``<runtime>/lib`` as a forced ``DT_RPATH`` (which ``LD_LIBRARY_PATH``
  cannot outrank), then re-read to confirm nothing still escapes. This neutralizes
  the toolchain's absolute build-prefix RUNPATH so ``libpython`` loads from the
  runtime, and is the pass the maps check then verifies for the launcher.

Trust boundary and residual: the inputs are the invoking interpreter's CPython
prefix (the setup-python toolcache when ``--require-prefix-under`` is set) and
the caller-staged ``--site-packages`` tree, and the finished tree is chowned
root and stripped of group/other write by the caller (the supervisor re-verifies
that ownership). This script does not inspect how ``--site-packages`` was
installed. The repository workflows stage it from ``uv.lock``: ``uv export
--locked`` hash-pinned registry distributions installed with ``--require-hashes
--no-deps``, then the commit-pinned ``axiom-oracles`` git dependency and the
project itself with ``--no-deps``, then a diff against the ``uv sync --locked``
environment. The issue233 Canada diagnostic passes instead the purelib of a
``uv sync --frozen`` environment; that sync is its job's only uv call, the job
installs nothing with pip, and only this script's call names the purelib.
``tests/test_verification_site_packages_lock.py`` enforces both forms, reads
``--site-packages`` with this script's own argument parser, and fails a
workflow whose text names the staged tree outside staging and this script's call.
That staging builds three kinds of input: the sdists the lock pins with no wheel
for the interpreter (pyiceberg 0.10.0; pyroaring 1.0.3 on 3.14), the git
dependency and the project. In bulk-encode, golden-regeneration and
targeted-signed-reencode each build runs uncached (``--no-cache``) with
``--build-constraints`` set to the hash-pinned export of the lock's ``build``
dependency group, so uv verifies every build backend it installs against
``uv.lock``. uv would still build with a backend that export omits, unpinned;
``scripts/check_locked_builds.py`` (the ``locked-builds`` CI job) builds each
of those inputs with ``uv build --require-hashes``, which refuses an omitted or
unhashed one. It builds on 3.13, which these workflows use, and on 3.14, the
default of the organization's reusable ``validate-rulespec.yml``, which also
stages this lock. Every uv call in the staging passes ``--no-config``, so
neither the runner's user ``uv.toml`` nor a parent directory's uv config can
change what it installs or builds. What remains unpinned everywhere is the
runner's C toolchain, which compiles pyiceberg's and pyroaring's extensions
(pyiceberg's build drops its Cython extension silently if compiling it fails).
When the ``--encoder-*`` attestation arguments are given, the attested commit's
bytes replace the staged ``axiom_encode`` package.
A pinned dependency carrying hostile ELF metadata (an absolute ``DT_NEEDED``, a
``DT_AUDIT`` hook, a decoy section) is NOT statically audited here — such a
dependency already executes its own code inside the signer, so metadata-level
auditing adds no protection beyond the dependency-provenance trust already
extended, and the run-path repin plus root-ownership bound the writable-path
vectors that do matter.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Prefixes that are never a self-contained CPython runtime. Copying one of
# these (e.g. /usr, whose sys.base_prefix the system interpreter reports)
# means the caller resolved the wrong interpreter; fail before the copy.
FORBIDDEN_PREFIXES = (
    "/",
    "/usr",
    "/usr/local",
    "/opt",
    "/etc",
    "/bin",
    "/sbin",
    "/lib",
)

# A real CPython prefix (toolcache or standalone build) is ~20k files. Anything
# far past that is a wrong-prefix copy about to fill the disk. Overridable for
# legitimately larger local prefixes (--max-runtime-files).
DEFAULT_MAX_RUNTIME_FILES = 100_000

# Startup-code carriers that must not exist anywhere in the provisioned
# runtime, INCLUDING the staged site-packages (the launcher runs -I, which
# still processes site-packages .pth lines and imports sitecustomize at start).
# CPython imports sitecustomize/usercustomize by MODULE NAME, so every
# importable form must be covered — a bare `sitecustomize.py` glob leaves the
# package dir, the .pyc, and the extension-module forms executing.
_FORBIDDEN_STARTUP_GLOBS = (
    "*.pth",
    "*._pth",
    "*.egg-link",
    "pyvenv.cfg",
    "pybuilddir.txt",
    "__editable__*",
    "sitecustomize",
    "sitecustomize.*",
    "usercustomize",
    "usercustomize.*",
)


def _count_files_copy_equivalent(source: Path, limit: int) -> None:
    """Bound the copy the way copytree(symlinks=False) will actually perform it.

    copytree with symlinks=False FOLLOWS symlinks, so the count must too, and
    a link escaping the source prefix (`x -> /usr`) must refuse rather than
    count (or copy) the outside world. Diamonds (`lib64 -> lib`) are counted
    twice exactly as copytree copies them twice; only a directory whose real
    path appears among its own traversal ancestors — copytree's infinite
    recursion — refuses.
    """
    source_resolved = source.resolve(strict=True)

    def walk(directory: Path, ancestors: frozenset[Path], count: int) -> int:
        real_directory = directory.resolve(strict=True)
        if real_directory in ancestors:
            raise SystemExit(
                f"refusing to provision: symlink cycle at {directory} in {source}"
            )
        ancestors = ancestors | {real_directory}
        with os.scandir(directory) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                if entry.is_symlink():
                    target = entry_path.resolve(strict=False)
                    if not target.is_relative_to(source_resolved):
                        raise SystemExit(
                            "refusing to provision: symlink escapes the source "
                            f"prefix: {entry_path} -> {target}"
                        )
                if entry.is_dir(follow_symlinks=True):
                    count = walk(entry_path, ancestors, count)
                else:
                    count += 1
                    if count > limit:
                        raise SystemExit(
                            f"refusing to provision: {source} holds more than "
                            f"{limit} files — not a python runtime prefix"
                        )
        return count

    walk(source, frozenset(), 0)


def _assert_sane_source_prefix(
    source_runtime: Path, require_under: Path | None, max_files: int
) -> None:
    if str(source_runtime) in FORBIDDEN_PREFIXES:
        raise SystemExit(
            f"refusing to provision from {source_runtime}: not a self-contained "
            "python prefix (the invoking interpreter is a system python)"
        )
    if require_under is not None:
        resolved_parent = require_under.resolve(strict=True)
        if not source_runtime.is_relative_to(resolved_parent):
            raise SystemExit(
                f"refusing to provision: source prefix {source_runtime} is not "
                f"under required parent {resolved_parent}"
            )
    _count_files_copy_equivalent(source_runtime, max_files)


def _stage_runtime_tree(
    source_runtime: Path, runtime: Path, site_packages: Path
) -> None:
    """Copy the interpreter prefix, swap in staged site-packages, then purge.

    The purge MUST run after the site-packages swap: the staged tree is
    pip-produced content and could itself carry .pth/sitecustomize startup
    hooks that the launcher's -I mode would execute.
    """
    shutil.copytree(source_runtime, runtime, symlinks=False)
    target_site_packages = (
        runtime
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    shutil.rmtree(target_site_packages)
    shutil.copytree(site_packages.resolve(strict=True), target_site_packages)
    _purge_stdlib_zip_slots(runtime)
    _purge_startup_carriers(runtime)
    _purge_path_configuration_markers(runtime)


def _remove_entry(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)


def _purge_stdlib_zip_slots(runtime: Path) -> None:
    """Remove whatever fills the stdlib zip slot of each library directory.

    CPython puts ``<prefix>/<PLATLIBDIR>/python3XY[t].zip`` on sys.path
    unconditionally (even when absent), during path configuration, so it is
    searched under ``-I -S`` too and before any trusted code runs. Both
    zipimport (a zip file) and the path finder (a plain directory of that
    name) import from it. The name varies with the free-threaded ABI (``t``)
    and the directory with PLATLIBDIR (lib vs lib64), so remove every
    ``python3*.zip`` entry, file or directory, in any case (``str.casefold``),
    directly in each candidate library directory. The full lib/ tree we copied
    makes a stdlib zip redundant; the same name elsewhere is a plain data file.
    """
    for library_name in sorted({"lib", "lib64", sys.platlibdir}):
        library = runtime / library_name
        if library.is_symlink() or not library.is_dir():
            continue
        for entry in sorted(library.iterdir()):
            name = entry.name.casefold()
            if name.startswith("python3") and name.endswith(".zip"):
                _remove_entry(entry)


def _purge_path_configuration_markers(runtime: Path) -> None:
    """Remove the build-tree and nested library entries path configuration reads.

    Path configuration takes ``<directory>/Modules/Setup.local`` as the mark of
    a build tree in the directory it treats as the interpreter's, and then
    moves sys.prefix to the build's configured prefix. macOS builds that
    derive that directory from libpython's location can take the prefix root.
    The CPython 3.14.0 macOS build used for the #2370 checks starts its
    prefix search in libpython's own directory, where a nested
    ``lib/lib/python3XY.zip`` or ``lib/lib/python3.X/os.py`` moves
    sys.prefix to ``lib/``. Remove every ``Modules`` entry, in any case, from
    the prefix root and from each library directory, and every ``lib`` or
    ``lib64`` entry from each library directory. The real ``Setup.local``
    under ``lib/python3.X/config-*/`` stays. Names compare with
    ``str.casefold``, which maps U+017F LATIN SMALL LETTER LONG S to ``s``:
    the default macOS file system resolves ``Modules`` to a name spelled with
    it, and ``str.lower`` leaves it unchanged.
    """
    library_names = sorted({"lib", "lib64", sys.platlibdir})
    nested_names = {"modules", *(name.casefold() for name in library_names)}
    for directory, forbidden in [
        (runtime, {"modules"}),
        *((runtime / name, nested_names) for name in library_names),
    ]:
        if directory.is_symlink() or not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if entry.name.casefold() in forbidden:
                _remove_entry(entry)


def _purge_startup_carriers(root: Path) -> None:
    """Remove every startup carrier under ``root``, file or directory.

    Patterns match in any case: a wildcard glob is case-sensitive by default
    on POSIX, so ``EVIL.PTH`` and ``PYTHON3.13._PTH`` would survive it, and path
    configuration's open of ``bin/python3.13._pth`` finds the latter on the
    default macOS file system, which ignores case. The case-insensitive match
    (``re.IGNORECASE``) also takes U+017F LATIN SMALL LETTER LONG S for ``s``
    and U+212A KELVIN SIGN for ``k``, as that file system does.
    """
    # Materialize every match BEFORE deleting: rglob is a lazy walker, and
    # rmtree-ing a directory it has yielded but not yet descended into would
    # make the walk fail. Collect first, then delete, guarding against a path
    # already removed by an earlier (ancestor) deletion.
    doomed = sorted(
        {
            match
            for pattern in _FORBIDDEN_STARTUP_GLOBS
            for match in root.rglob(pattern, case_sensitive=False)
        }
    )
    for forbidden in doomed:
        if forbidden.is_symlink() or forbidden.is_file():
            forbidden.unlink()
        elif forbidden.is_dir():
            # `sitecustomize/` as a package directory is importable too.
            shutil.rmtree(forbidden)


def _purge_interpreter_directory(runtime: Path, interpreter: Path) -> None:
    """Keep only regular files, none named ``Modules``, beside the interpreter.

    Builds that search from ``bin/`` can use a ``bin/lib/python3.X`` tree to
    set sys.prefix or read ``bin/Modules/Setup.local`` as a build-tree marker
    under ``-I -S``. The supervisor refuses the marker in every directory
    the search could read, on every platform, whichever directory a build
    starts from. An interpreter at the prefix root has lib/ beside it, so
    refuse that layout rather than purge the runtime's own directories.
    ``Modules`` matches in any case, under ``str.casefold``.
    """
    interpreter_directory = interpreter.parent
    if interpreter_directory == runtime:
        raise SystemExit(
            f"refusing to provision: the interpreter {interpreter} sits at the "
            "prefix root; it must sit in a directory of its own, such as bin/"
        )
    for entry in sorted(interpreter_directory.iterdir()):
        if (
            entry.is_symlink()
            or not entry.is_file()
            or entry.name.casefold() == "modules"
        ):
            _remove_entry(entry)


# gABI: $ORIGIN / ${ORIGIN}; a bare $ORIGIN token ends at a non-identifier
# char, so "$ORIGIN_evil" is NOT the token and stays unexpanded (→ unsafe).
_ORIGIN_TOKEN = re.compile(r"\$(?:\{ORIGIN\}|ORIGIN(?![0-9A-Z_a-z]))")


def _is_elf(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _path_inside(path_text: str, runtime_resolved: Path) -> bool:
    """Inside iff BOTH the lexically normalized path AND the symlink-resolved
    path stay within the runtime.

    Lexical-only accepts ``/runtime/alias/../lib`` where ``alias`` is a symlink
    pointing outside (the loader follows the link before ``..``, landing out);
    resolve-only accepts ``/outside/alias`` symlinked into the runtime (the
    loader reads the literal, retargetable path). Requiring both closes each.
    """
    normalized = Path(os.path.normpath(path_text))
    if not normalized.is_relative_to(runtime_resolved):
        return False
    resolved = Path(path_text).resolve(strict=False)
    return resolved.is_relative_to(runtime_resolved)


def _origin_expand(component: str, object_dir: Path) -> str:
    return _ORIGIN_TOKEN.sub(str(object_dir), component)


def _rpath_component_inside(
    component: str, object_dir: Path, runtime_resolved: Path
) -> bool:
    """A DT_RPATH/DT_RUNPATH (or path-bearing DT_NEEDED) entry is safe only if,
    after per-object $ORIGIN expansion, it is absolute and — both lexically and
    after symlink resolution — strictly inside the runtime.

    ``object_dir`` is the ELF's directory; we provision in place at the final
    location, so $ORIGIN evaluation is exact. Empty, cwd-relative, and escaping
    entries are all unsafe.
    """
    if not component:
        return False
    expanded = _origin_expand(component, object_dir)
    if not expanded.startswith("/"):
        return False
    return _path_inside(expanded, runtime_resolved)


def _rewrite_rpath_for_object(
    rpath: str, object_dir: Path, runtime_resolved: Path, target: str
) -> tuple[str, bool]:
    """Keep safe components verbatim; collapse every unsafe one to the pinned
    lib dir. Returns (new_rpath, changed)."""
    parts: list[str] = []
    changed = False
    for component in rpath.split(":"):
        if _rpath_component_inside(component, object_dir, runtime_resolved):
            keep = component
        else:
            keep = target
            changed = True
        if keep not in parts:
            parts.append(keep)
    return ":".join(parts), changed


def _print_rpath(patchelf: str, path: Path) -> str | None:
    """Return the object's combined DT_RPATH/DT_RUNPATH, or None if patchelf
    cannot read it (a non-dynamic object such as a `.o`, or one with no run
    path). patchelf collapses RPATH and RUNPATH into a single reported value.
    """
    result = subprocess.run(
        [patchelf, "--print-rpath", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    # patchelf appends exactly one trailing newline; a leading space would be
    # part of a (malformed) run-path value, so strip only that newline.
    return result.stdout[:-1] if result.stdout.endswith("\n") else result.stdout


def _relocate_elf_rpaths(runtime: Path, patchelf: str) -> int:
    """Repin every copied ELF whose DT_RPATH/DT_RUNPATH escapes the runtime.

    The hosted-toolchain CPython is built --enable-shared with an absolute
    RUNPATH into its build prefix, so a byte-copy keeps loading libpython from
    the ORIGINAL (user-writable) location. Each escaping run-path component
    (after per-object $ORIGIN expansion, requiring both lexical and resolved
    containment) is rewritten to the pinned <runtime>/lib as a forced DT_RPATH,
    which LD_LIBRARY_PATH cannot outrank; patchelf --print-rpath then re-reads
    the object to confirm nothing still escapes.

    This is a best-effort hardening pass over trusted inputs (the interpreter
    prefix and the uv.lock-staged site-packages). The load-bearing guarantee for
    the launcher interpreter is the empirical /proc/self/maps check in
    _assert_self_contained, not this static rewrite.
    """
    runtime_resolved = runtime.resolve(strict=True)
    target_rpath = str(runtime_resolved / "lib")
    rewritten = 0
    for path in sorted(runtime.rglob("*")):
        if path.is_symlink() or not path.is_file() or not _is_elf(path):
            continue
        current = _print_rpath(patchelf, path)
        if not current:
            continue
        new_rpath, changed = _rewrite_rpath_for_object(
            current, path.parent, runtime_resolved, target_rpath
        )
        if not changed:
            continue
        subprocess.run(
            [patchelf, "--force-rpath", "--set-rpath", new_rpath, str(path)],
            check=True,
        )
        after = _print_rpath(patchelf, path)
        _, still_escapes = _rewrite_rpath_for_object(
            after or "", path.parent, runtime_resolved, target_rpath
        )
        if still_escapes:
            raise SystemExit(
                f"{path}: run-path still escapes the runtime after relocation: "
                f"{after!r}"
            )
        rewritten += 1
    return rewritten


def _assert_self_contained(
    runtime: Path, source_runtime: Path, interpreter: Path
) -> None:
    """Prove the launcher's interpreter loads nothing from the source prefix and
    pins libpython to the runtime.

    Runs the interpreter exactly as the launcher will (-I, site enabled, so a
    surviving .pth would execute and show up) with an explicit minimal
    environment (no LD_LIBRARY_PATH). On Linux it then requires, from a
    non-empty /proc/self/maps: the provisioned interpreter's own binary is
    mapped (non-vacuity — proves the runtime interpreter actually ran, for both
    shared and static-libpython builds), NO file mapping under the
    (user-writable) source prefix, and every libpython mapping (if any) under
    the runtime. It deliberately does NOT require every mapping to be inside the
    runtime — the root-owned system loader and libc legitimately map from /lib,
    /usr/lib, etc. This bounds the launcher interpreter's own load-time closure.
    C-extensions the encoder imports later are OUTSIDE this probe: the run-path
    repin neutralizes their escaping DT_RPATH/DT_RUNPATH, but an absolute
    DT_NEEDED or DT_AUDIT in one of them is not covered here and remains bounded
    by the pinned-dependency provenance boundary documented below.

    The launcher is a `#!<interpreter> -I` shebang, and Linux truncates the
    shebang interpreter at whitespace, so a destination path containing
    whitespace would make the launcher select a different interpreter than this
    execve-based probe validated. Refuse such a path up front.
    """
    if any(character.isspace() for character in str(interpreter)):
        raise SystemExit(
            f"interpreter path is not shebang-safe (contains whitespace): {interpreter}"
        )
    probe_code = (
        "import json, sys\n"
        "maps = []\n"
        "try:\n"
        "    with open('/proc/self/maps') as handle:\n"
        "        for line in handle:\n"
        "            parts = line.split(None, 5)\n"
        "            if len(parts) == 6 and parts[5].startswith('/'):\n"
        "                maps.append(parts[5].strip())\n"
        "except FileNotFoundError:\n"
        "    pass\n"
        "print(json.dumps({\n"
        "    'base_prefix': sys.base_prefix,\n"
        "    'version': list(sys.version_info[:2]),\n"
        "    'maps': sorted(set(maps)),\n"
        "}))\n"
    )
    result = subprocess.run(
        [str(interpreter), "-I", "-c", probe_code],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    report = json.loads(result.stdout)
    runtime_resolved = runtime.resolve(strict=True)
    source_resolved = source_runtime.resolve(strict=True)
    if Path(report["base_prefix"]).resolve() != runtime_resolved:
        raise SystemExit(
            f"provisioned interpreter reports base_prefix {report['base_prefix']}, "
            f"expected {runtime}"
        )
    if tuple(report["version"]) != sys.version_info[:2]:
        raise SystemExit(
            f"provisioned interpreter is python {report['version']}, the "
            f"provisioning interpreter is {list(sys.version_info[:2])}"
        )
    if sys.platform == "linux":
        # Fail closed: an empty maps list means the probe observed nothing (a
        # kernel without /proc, a hardened readfile), so the containment claim
        # is unverified rather than satisfied.
        if not report["maps"]:
            raise SystemExit(
                "self-containment probe observed no /proc/self/maps entries; "
                "cannot verify the provisioned runtime"
            )
        # Non-vacuity, build-agnostic: the probe MUST have mapped this exact
        # interpreter binary from the runtime, proving it ran the provisioned
        # interpreter rather than passing on an empty/foreign map set. This holds
        # for both --enable-shared (libpython.so) and static-libpython builds
        # (e.g. python-build-standalone), where there is no shared libpython to
        # require.
        interpreter_resolved = str(interpreter.resolve(strict=True))
        if interpreter_resolved not in report["maps"]:
            raise SystemExit(
                "self-containment probe did not map the provisioned interpreter "
                f"{interpreter_resolved}; observed {sorted(report['maps'])[:5]}"
            )
        # /proc/self/maps paths are kernel-canonical; compare against resolved
        # bases so a symlinked prefix component cannot desync the containment.
        escaped = [m for m in report["maps"] if Path(m).is_relative_to(source_resolved)]
        if escaped:
            raise SystemExit(
                "provisioned interpreter still maps code from the source "
                f"prefix: {escaped}"
            )
        # Any libpython that IS mapped (shared builds) must come from the runtime;
        # a static build maps none, which is fine — libpython is baked into the
        # root-owned interpreter binary already required above.
        libpython = [m for m in report["maps"] if "libpython" in Path(m).name]
        stray = [m for m in libpython if not Path(m).is_relative_to(runtime_resolved)]
        if stray:
            raise SystemExit(f"libpython mapped outside the runtime: {stray}")


def _resolve_trusted_git(raw_git: Path) -> Path:
    """Admit one immutable, root-owned Git executable by exact path."""

    if not raw_git.is_absolute() or Path(os.path.normpath(raw_git)) != raw_git:
        raise SystemExit("trusted git path must be absolute and normalized")
    cursor = Path(raw_git.anchor)
    for part in raw_git.parts[1:]:
        cursor /= part
        if cursor.is_symlink():
            raise SystemExit(f"trusted git path contains a symlink: {raw_git}")
    try:
        resolved = raw_git.resolve(strict=True)
    except OSError as exc:
        raise SystemExit(f"trusted git path does not exist: {raw_git}") from exc
    metadata = resolved.stat()
    if not stat.S_ISREG(metadata.st_mode) or not os.access(resolved, os.X_OK):
        raise SystemExit(f"trusted git path is not an executable file: {resolved}")
    for component in (resolved, *resolved.parents):
        component_metadata = component.stat()
        if component_metadata.st_uid != 0:
            raise SystemExit(f"trusted git path is not root-owned: {component}")
        if component_metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise SystemExit(
                f"trusted git path is group- or other-writable: {component}"
            )
    if metadata.st_mode & (stat.S_ISUID | stat.S_ISGID):
        raise SystemExit("trusted git executable must not be setuid or setgid")
    return resolved


# The global options of every Git read of the guard's corpus attestation
# carry (cli._CARRY_GIT_CONFIG). The wrapper accepts exactly this prefix, all
# constants, for the carry's own reads. The wrapper's own options already
# turn off fsmonitor, hooks and attribute files; the stat settings, the
# submodule and untracked-file settings are not among them, and the carry's
# status and index reads need them, so the prefix is not redundant.
_CARRY_GIT_CONFIG = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.checkStat=default",
    "-c",
    "core.trustctime=true",
    "-c",
    "core.ignoreStat=false",
    "-c",
    "core.untrackedCache=false",
    "-c",
    "diff.ignoreSubmodules=none",
    "-c",
    "status.showUntrackedFiles=all",
    "-c",
    f"core.attributesFile={os.devnull}",
    "-c",
    f"core.hooksPath={os.devnull}",
)


def _install_trusted_git_wrapper(
    tool_directory: Path, interpreter: Path, trusted_git: Path
) -> Path:
    """Install a narrowly scoped Git command broker into the isolated PATH."""

    snapshot_clone_code = r"""
def snapshot_clone(options):
    # This is a data-only clone for execution evidence, never a general Git transport.
    import configparser
    import pathlib
    import shlex
    import shutil
    import stat
    import tempfile

    def directory_fd(raw):
        path = pathlib.Path(raw)
        if not path.is_absolute() or raw != os.path.normpath(raw) or raw != str(path):
            refuse('snapshot clone requires normalized absolute local paths')
        fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in path.parts[1:]:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            return fd
        except BaseException:
            os.close(fd)
            raise

    def canonical(raw, exists=True):
        path = pathlib.Path(raw)
        if not path.is_absolute() or raw != os.path.normpath(raw) or raw != str(path):
            refuse('snapshot clone requires normalized absolute local paths')
        fd = directory_fd(raw if exists else str(path.parent))
        os.close(fd)
        if not exists and path.is_symlink():
            refuse('snapshot clone rejects symlink destinations')
        return path

    def read_regular(path):
        parent_fd = directory_fd(str(path.parent))
        try:
            before = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode):
                refuse('snapshot clone requires regular metadata files')
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent_fd)
            with os.fdopen(fd, 'rb') as stream:
                opened = os.fstat(stream.fileno())
                data = stream.read()
            after = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
            identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if identity(before) != identity(opened) or identity(before) != identity(after):
                refuse('snapshot clone metadata changed while reading')
            return data
        finally:
            os.close(parent_fd)

    if cursor != 0 or len(options) != 5 or options[:3] != ['--no-local', '--no-hardlinks', '--no-checkout']:
        refuse('snapshot clone requires the exact data-only invocation')
    source = canonical(options[3])
    destination = canonical(options[4], exists=False)
    parent = canonical(str(destination.parent))
    parent_stat = parent.stat()
    if (not parent.name.startswith('axiom-execution-snapshot-')
            or parent_stat.st_uid != os.geteuid()
            or stat.S_IMODE(parent_stat.st_mode) != 0o700
            or any(parent.iterdir())):
        refuse('snapshot clone requires a fresh private snapshot directory')
    if destination.exists() or destination.is_symlink():
        refuse('snapshot clone destination must not exist')
    if source == destination or source in destination.parents or destination in source.parents:
        refuse('snapshot clone source and destination must be disjoint')
    gitdir = canonical(str(source / '.git'))
    if any((gitdir / name).exists() or (gitdir / name).is_symlink() for name in
           ('commondir', 'objects/info/alternates', 'objects/info/http-alternates')):
        refuse('snapshot clone rejects shared or alternate object stores')
    # Reject every link/special file, including ignored config/hooks. Never follow them.
    for directory, dirs, files in os.walk(gitdir, followlinks=False):
        for name in dirs + files:
            mode = pathlib.Path(directory, name).lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                refuse('snapshot clone rejects non-regular repository metadata')
    config = configparser.RawConfigParser(strict=True)
    try:
        config.read_string(read_regular(gitdir / 'config').decode('utf-8'))
        if config.get('core', 'repositoryformatversion') != '0' or any(
            section.lower() == 'extensions' for section in config.sections()
        ):
            refuse('snapshot clone rejects unsupported repository formats')
    except (ValueError, UnicodeError, configparser.Error):
        refuse('snapshot clone cannot validate repository format')
    source_identity = tuple((p.stat().st_dev, p.stat().st_ino) for p in (source, gitdir, parent))
    head = read_regular(gitdir / 'HEAD')
    with tempfile.TemporaryDirectory(prefix='axiom-sanitized-git-', dir=parent) as temp:
        clean = pathlib.Path(temp) / 'source'
        clean_git = clean / '.git'
        clean_git.mkdir(parents=True)
        # Only object/ref data is copied. Source config/includes, hooks and templates
        # never reach Git or upload-pack. All native executables are the trusted Git.
        for name in ('HEAD', 'packed-refs', 'shallow'):
            path = gitdir / name
            if path.exists():
                (clean_git / name).write_bytes(read_regular(path))
        for name in ('objects', 'refs'):
            tree = canonical(str(gitdir / name))
            for directory, dirs, files in os.walk(tree, followlinks=False):
                target = clean_git / pathlib.Path(directory).relative_to(gitdir)
                target.mkdir(parents=True, exist_ok=True)
                for child in dirs:
                    canonical(str(pathlib.Path(directory, child)))
                for child in files:
                    relative = (pathlib.Path(directory) / child).relative_to(gitdir).as_posix()
                    if relative in ('objects/info/alternates', 'objects/info/http-alternates'):
                        refuse('snapshot clone rejects late alternate object stores')
                    (target / child).write_bytes(read_regular(pathlib.Path(directory, child)))
        (clean_git / 'config').write_text('[core]\nrepositoryformatversion = 0\nbare = false\n')
        if read_regular(gitdir / 'HEAD') != head or source_identity != tuple(
            (p.stat().st_dev, p.stat().st_ino) for p in (source, gitdir, parent)
        ):
            refuse('snapshot clone origin changed')
        if destination.exists() or destination.is_symlink():
            refuse('snapshot clone destination appeared')
        canonical(str(parent))
        if (parent.stat().st_dev, parent.stat().st_ino) != source_identity[-1]:
            refuse('snapshot clone parent changed')
        if any((clean_git / name).exists() or (clean_git / name).is_symlink() for name in
               ('commondir', 'objects/info/alternates', 'objects/info/http-alternates')):
            refuse('snapshot clone sanitized metadata has external references')
        destination.mkdir(mode=0o700)
        destination_identity = (destination.stat().st_dev, destination.stat().st_ino)
        try:
            upload = shlex.join([git, '-c', 'core.hooksPath=/dev/null',
                                'upload-pack'])
            command = [*trusted, '-c', 'init.templateDir=', '-c', 'protocol.allow=never',
                       '-c', 'protocol.file.allow=always', 'clone', '--no-local',
                       '--no-hardlinks', '--no-checkout', '--template=',
                       '--upload-pack=' + upload, '--', str(clean), str(destination)]
            result = subprocess.run(command, capture_output=True, timeout=60)
            if result.returncode:
                refuse('snapshot clone failed: ' + result.stderr.decode('utf-8', errors='replace'))
            # Do not leave the transient sanitized source as a misleading origin.
            result = subprocess.run([*trusted, '-C', str(destination), 'remote', 'remove', 'origin'],
                                    capture_output=True, timeout=10)
            if result.returncode:
                refuse('snapshot clone could not remove transient origin')
            canonical(str(source))
            canonical(str(gitdir))
            canonical(str(parent))
            canonical(str(destination))
            if (destination.stat().st_dev, destination.stat().st_ino) != destination_identity:
                refuse('snapshot clone destination changed')
            if read_regular(gitdir / 'HEAD') != head or source_identity != tuple(
                (p.stat().st_dev, p.stat().st_ino) for p in (source, gitdir, parent)
            ):
                refuse('snapshot clone source identity changed')
        except BaseException:
            if (not destination.is_symlink() and destination.is_dir()
                    and (destination.stat().st_dev, destination.stat().st_ino) == destination_identity):
                shutil.rmtree(destination)
            raise
    raise SystemExit(0)
"""
    wrapper = tool_directory / "git"
    content = (
        f"#!{interpreter} -I\n"
        "import os\n"
        "import re\n"
        "import subprocess\n"
        "import sys\n"
        f"git = {str(trusted_git)!r}\n"
        "# Refusals exit with their own status, so a caller never reads one as a\n"
        "# Git answer such as 'not a symbolic ref' or 'no matches' (both exit 1).\n"
        "REFUSED = 126\n"
        "def refuse(message):\n"
        "    sys.stderr.write(message + '\\n')\n"
        "    raise SystemExit(REFUSED)\n"
        + snapshot_clone_code
        + "args = sys.argv[1:]\n"
        "cursor = 0\n"
        "if args[:1] == ['-C']:\n"
        "    if len(args) < 3:\n"
        "        refuse('trusted git wrapper requires a command after -C')\n"
        "    cursor = 2\n"
        "# The guard's corpus attestation carry reads with settings of its own:\n"
        "# exactly these global options, all constants, and nothing after them\n"
        "# but a command. Only that prefix is accepted, and only with the\n"
        "# carry's own read shapes (carry_options below).\n"
        f"CARRY_CONFIG = {list(_CARRY_GIT_CONFIG)!r}\n"
        "carry = False\n"
        "if cursor == 2 and args[2:2 + len(CARRY_CONFIG)] == CARRY_CONFIG:\n"
        "    carry = True\n"
        "    cursor += len(CARRY_CONFIG)\n"
        "carry_commands = {\n"
        "    'cat-file', 'config', 'diff-tree', 'ls-files', 'ls-tree',\n"
        "    'rev-parse', 'status',\n"
        "}\n"
        "allowed = {\n"
        "    'add', 'cat-file', 'diff', 'for-each-ref', 'grep', 'log',\n"
        "    'ls-files', 'ls-tree', 'merge-base',\n"
        "    'remote', 'rev-list', 'rev-parse', 'show', 'show-ref', 'status',\n"
        "    'symbolic-ref', 'clone',\n"
        "}\n"
        "if cursor >= len(args) or args[cursor] not in (\n"
        "    carry_commands if carry else allowed\n"
        "):\n"
        "    selected = args[cursor] if cursor < len(args) else '<missing>'\n"
        "    refuse(f'trusted git wrapper refused command: {selected}')\n"
        "command = args[cursor]\n"
        "options = args[cursor + 1:]\n"
        "def safe_ref(value):\n"
        "    return re.fullmatch(\n"
        "        r'(?:HEAD|main|origin/main|[0-9a-f]{40})(?:\\^\\{commit\\})?',\n"
        "        value,\n"
        "    ) is not None\n"
        "def safe_range(value):\n"
        "    parts = value.split('..')\n"
        "    return len(parts) == 2 and all(safe_ref(part) for part in parts)\n"
        "def safe_path(value):\n"
        "    return (\n"
        "        bool(value)\n"
        "        and not value.startswith(('-', ':', '/'))\n"
        "        and not any(character in value for character in '*?[\\\\')\n"
        "        and all(part not in {'', '.', '..'} for part in value.split('/'))\n"
        "    )\n"
        "def carry_options():\n"
        "    full = r'[0-9a-f]{40}'\n"
        "    if command == 'ls-tree':\n"
        "        if len(options) == 6:\n"
        "            return (\n"
        "                options[:3] == ['-z', '-l', '--full-tree']\n"
        "                and re.fullmatch(full, options[3]) is not None\n"
        "                and options[4] == '--'\n"
        "                and safe_path(options[5])\n"
        "            )\n"
        "        return (\n"
        "            len(options) == 5\n"
        "            and options[:2] == ['-z', '--full-tree']\n"
        "            and re.fullmatch(full, options[2]) is not None\n"
        "            and options[3] == '--'\n"
        "            and options[4].endswith('/')\n"
        "            and safe_path(options[4][:-1])\n"
        "        )\n"
        "    if command == 'cat-file':\n"
        "        return (\n"
        "            len(options) == 2\n"
        "            and options[0] == 'blob'\n"
        "            and re.fullmatch(full, options[1]) is not None\n"
        "        )\n"
        "    if command == 'diff-tree':\n"
        "        return (\n"
        "            len(options) == 8\n"
        "            and options[:6] == [\n"
        "                '-r', '-z', '--raw', '--no-renames', '--no-ext-diff',\n"
        "                '--ignore-submodules=none',\n"
        "            ]\n"
        "            and all(re.fullmatch(full, value) is not None for value in options[6:])\n"
        "        )\n"
        "    if command == 'status':\n"
        "        return options == [\n"
        "            '--porcelain=v1', '-z', '--ignore-submodules=none',\n"
        "            '--untracked-files=all',\n"
        "        ]\n"
        "    if command == 'ls-files':\n"
        "        return options in (['-v', '-z'], ['--others', '-z', '--', '.'])\n"
        "    if command == 'config':\n"
        "        return options == ['--bool', '--default', 'false', 'core.sparseCheckout']\n"
        "    if command == 'rev-parse':\n"
        "        return options in (['--show-toplevel'], ['--verify', 'HEAD^{commit}'])\n"
        "    return False\n"
        "def allowed_options():\n"
        "    if carry:\n"
        "        return carry_options()\n"
        "    if command == 'add':\n"
        "        repository = args[1] if args[:1] == ['-C'] else ''\n"
        "        return (\n"
        "            cursor == 2\n"
        "            and os.path.isabs(repository)\n"
        "            and os.path.normpath(repository) == repository\n"
        "            and os.path.realpath(repository) == repository\n"
        "            and os.path.isdir(repository)\n"
        "            and len(options) >= 2\n"
        "            and options[0] == '--'\n"
        "            and all(safe_path(value) for value in options[1:])\n"
        "        )\n"
        "    if command == 'cat-file':\n"
        "        return options == ['--batch'] or (\n"
        "            len(options) == 2\n"
        "            and options[0] == 'blob'\n"
        "            and re.fullmatch(r'[0-9a-f]{40}', options[1]) is not None\n"
        "        )\n"
        "    if command == 'diff':\n"
        "        if options == [\n"
        "            '--cached', '--name-only', '--no-renames', '-z',\n"
        "        ]:\n"
        "            return True\n"
        "        if (\n"
        "            options[:3] == ['--binary', 'HEAD', '--']\n"
        "            and all(safe_path(value) for value in options[3:])\n"
        "        ):\n"
        "            return True\n"
        "        changed_prefix = [\n"
        "            '--name-only', '--no-renames', '--diff-filter=ACDMRT', '-z'\n"
        "        ]\n"
        "        if options[:4] == changed_prefix:\n"
        "            revisions = options[4:]\n"
        "            if revisions[:1] == ['--end-of-options']:\n"
        "                return (\n"
        "                    len(revisions) in {3, 4}\n"
        "                    and revisions[-1] == '--'\n"
        "                    and all(\n"
        "                        safe_ref(value)\n"
        "                        for value in revisions[1:-1]\n"
        "                    )\n"
        "                )\n"
        "            return len(revisions) in {1, 2} and all(\n"
        "                safe_ref(value) for value in revisions\n"
        "            )\n"
        "        return (\n"
        "            options[:2] == ['--name-only', '--diff-filter=ACMRT']\n"
        "            and len(options) == 3\n"
        "            and safe_range(options[2])\n"
        "        )\n"
        "    if command == 'grep':\n"
        "        if options[:4] != ['-z', '-l', '-a', '-F']:\n"
        "            return False\n"
        "        option_cursor = 4\n"
        "        patterns = 0\n"
        "        while (\n"
        "            option_cursor + 1 < len(options)\n"
        "            and options[option_cursor] == '-e'\n"
        "            and safe_path(options[option_cursor + 1])\n"
        "            and patterns < 64\n"
        "        ):\n"
        "            option_cursor += 2\n"
        "            patterns += 1\n"
        "        return (\n"
        "            patterns > 0\n"
        "            and len(options) == option_cursor + 2\n"
        "            and safe_ref(options[option_cursor])\n"
        "            and options[option_cursor + 1] == '--'\n"
        "        )\n"
        "    if command == 'log':\n"
        "        historical_prefix = [\n"
        "            '--full-history', '-m', '--format=%H', '--no-renames',\n"
        "        ]\n"
        "        if options[:4] == historical_prefix:\n"
        "            return (\n"
        "                len(options) > 6\n"
        "                and re.fullmatch(r'[0-9a-f]{40}\\.\\.[0-9a-f]{40}', options[4]) is not None\n"
        "                and options[5] == '--'\n"
        "                and all(safe_path(value) for value in options[6:])\n"
        "            )\n"
        "        return options == [\n"
        "            '--format=%H', '--', 'pyproject.toml',\n"
        "            'src/axiom_encode/__init__.py', 'uv.lock',\n"
        "        ]\n"
        "    if command == 'ls-files':\n"
        "        if options in (['-z'], ['--stage', '-z']):\n"
        "            return True\n"
        "        prefix = ['--others', '--exclude-standard', '-z']\n"
        "        if options == prefix:\n"
        "            return True\n"
        "        return (\n"
        "            options[:4] == [*prefix, '--']\n"
        "            and all(safe_path(value) for value in options[4:])\n"
        "        )\n"
        "    if command == 'ls-tree':\n"
        "        for prefix, path_count in (\n"
        "            (['-z', '--full-tree'], 1),\n"
        "            (['-r', '-l', '-z', '--full-tree'], 0),\n"
        "            (['-z'], 1),\n"
        "            (['-r', '-z'], 0),\n"
        "        ):\n"
        "            boundary = len(prefix)\n"
        "            if options[:boundary + 1] != [*prefix, '--']:\n"
        "                continue\n"
        "            return (\n"
        "                len(options) == boundary + 2 + path_count\n"
        "                and re.fullmatch(\n"
        "                    r'[0-9a-f]{40}', options[boundary + 1]\n"
        "                ) is not None\n"
        "                and all(safe_path(value) for value in options[boundary + 2:])\n"
        "            )\n"
        "        return (\n"
        "            len(options) == 5\n"
        "            and options[:2] == ['-z', '--full-tree']\n"
        "            and safe_ref(options[2])\n"
        "            and options[3] == '--'\n"
        "            and safe_path(options[4])\n"
        "        ) or (\n"
        "            len(options) == 5\n"
        "            and options[:4] == ['-r', '-l', '-z', '--full-tree']\n"
        "            and safe_ref(options[4])\n"
        "        ) or (\n"
        "            len(options) == 6\n"
        "            and options[:5] == ['-r', '-t', '-l', '-z', '--full-tree']\n"
        "            and safe_ref(options[5])\n"
        "        ) or (\n"
        "            len(options) == 4\n"
        "            and options[0] == '-z'\n"
        "            and safe_ref(options[1])\n"
        "            and options[2] == '--'\n"
        "            and safe_path(options[3])\n"
        "        ) or (\n"
        "            len(options) == 3\n"
        "            and options[:2] == ['-r', '-z']\n"
        "            and safe_ref(options[2])\n"
        "        )\n"
        "    if command == 'merge-base':\n"
        "        return (\n"
        "            len(options) == 3\n"
        "            and options[0] == '--is-ancestor'\n"
        "            and all(safe_ref(value) for value in options[1:])\n"
        "        )\n"
        "    if command == 'remote':\n"
        "        return options == ['get-url', 'origin']\n"
        "    if command == 'for-each-ref':\n"
        "        # The encoder guard's replacement-ref check.\n"
        "        return options == ['--format=%(refname)', 'refs/replace/']\n"
        "    if command == 'show-ref':\n"
        "        return options == ['--verify', '--hash', 'refs/heads/main']\n"
        "    if command == 'symbolic-ref':\n"
        "        return options == ['--quiet', 'refs/heads/main']\n"
        "    if command == 'rev-list':\n"
        "        if (\n"
        "            len(options) == 2\n"
        "            and options[0] == '--first-parent'\n"
        "            and re.fullmatch(r'[0-9a-f]{40}', options[1]) is not None\n"
        "        ):\n"
        "            return True\n"
        "        return (\n"
        "            len(options) == 4\n"
        "            and options[:3] == ['--parents', '-n', '1']\n"
        "            and safe_ref(options[-1])\n"
        "        )\n"
        "    if command == 'clone':\n"
        "        return len(options) == 5 and options[:3] == ['--no-local', '--no-hardlinks', '--no-checkout']\n"
        "    if command == 'rev-parse':\n"
        "        if options in (\n"
        "            ['HEAD'], ['HEAD^{tree}'], ['--is-inside-work-tree'],\n"
        "            ['--show-prefix'],\n"
        "            ['--show-toplevel'], ['--show-toplevel', 'HEAD'],\n"
        "            ['--path-format=absolute', '--git-common-dir'],\n"
        "            ['--is-shallow-repository'],\n"
        "            ['--git-path', 'FETCH_HEAD'],\n"
        "            ['--git-path', 'refs/heads/main'],\n"
        "        ):\n"
        "            return True\n"
        "        if (\n"
        "            len(options) == 1\n"
        "            and re.fullmatch(\n"
        "                r'[0-9a-f]{40}\\^\\{(?:commit|tree)\\}', options[0]\n"
        "            ) is not None\n"
        "        ):\n"
        "            return True\n"
        "        return (\n"
        "            len(options) == 2\n"
        "            and options[0] == '--verify'\n"
        "            and safe_ref(options[1])\n"
        "        ) or (\n"
        "            len(options) == 3\n"
        "            and options[:2] == ['--verify', '--end-of-options']\n"
        "            and (\n"
        "                safe_ref(options[2])\n"
        "                or re.fullmatch(r'[0-9a-f]{40}\\^\\{tree\\}', options[2]) is not None\n"
        "            )\n"
        "        )\n"
        "    if command == 'show':\n"
        "        if options[:1] == ['--end-of-options']:\n"
        "            if len(options) != 3 or options[-1] != '--':\n"
        "                return False\n"
        "            revision = options[1]\n"
        "        elif len(options) == 1:\n"
        "            revision = options[0]\n"
        "        else:\n"
        "            return False\n"
        "        if ':' not in revision:\n"
        "            return False\n"
        "        ref, path = revision.split(':', 1)\n"
        "        return safe_ref(ref) and safe_path(path)\n"
        "    if command == 'status':\n"
        "        return options in (\n"
        "            ['--porcelain'], ['--porcelain', '--untracked-files=no'],\n"
        "            [\n"
        "                '--porcelain=v1', '-z', '--untracked-files=all',\n"
        "                '--ignored=matching',\n"
        "            ],\n"
        "            ['--porcelain=v1', '-z', '--untracked-files=all'],\n"
        "        )\n"
        "    return False\n"
        "if not allowed_options():\n"
        "    refuse(f'trusted git wrapper refused arguments for {command}')\n"
        "for name in tuple(os.environ):\n"
        "    if name.startswith('GIT_') or name == 'SSH_ASKPASS':\n"
        "        os.environ.pop(name, None)\n"
        "os.environ['GIT_ATTR_NOSYSTEM'] = '1'\n"
        "os.environ['GIT_CONFIG_GLOBAL'] = '/dev/null'\n"
        "os.environ['GIT_CONFIG_NOSYSTEM'] = '1'\n"
        "os.environ['GIT_GRAFT_FILE'] = '/dev/null'\n"
        "os.environ['GIT_NO_LAZY_FETCH'] = '1'\n"
        "os.environ['GIT_NO_REPLACE_OBJECTS'] = '1'\n"
        "os.environ['GIT_OPTIONAL_LOCKS'] = '0'\n"
        "os.environ['GIT_TERMINAL_PROMPT'] = '0'\n"
        "trusted = [\n"
        "    git, '--no-pager',\n"
        "    '-c', 'core.commitGraph=false',\n"
        "    '-c', 'advice.graftFileDeprecated=false',\n"
        "    '-c', 'core.fsmonitor=false',\n"
        "    '-c', 'core.hooksPath=/dev/null',\n"
        "    '-c', 'core.autocrlf=false',\n"
        "    '-c', 'core.safecrlf=true',\n"
        "    '-c', 'credential.helper=',\n"
        "    '-c', 'core.attributesFile=/dev/null',\n"
        "    '-c', 'core.sshCommand=false',\n"
        "    '-c', 'protocol.ext.allow=never',\n"
        "    '-c', 'diff.external=/usr/bin/false',\n"
        "    '-c', 'log.showSignature=false',\n"
        "    '-c', 'submodule.recurse=false',\n"
        "]\n"
        "if command == 'clone':\n"
        "    try:\n"
        "        snapshot_clone(options)\n"
        "    except (OSError, ValueError, subprocess.SubprocessError) as error:\n"
        "        refuse(f'snapshot clone refused: {error}')\n"
        "def worktree_sensitive():\n"
        "    if command == 'add':\n"
        "        return True\n"
        "    if command == 'status':\n"
        "        return True\n"
        "    if command != 'diff':\n"
        "        return False\n"
        "    if options[:3] == ['--binary', 'HEAD', '--']:\n"
        "        return True\n"
        "    prefix = [\n"
        "        '--name-only', '--no-renames', '--diff-filter=ACDMRT', '-z'\n"
        "    ]\n"
        "    if options[:4] != prefix:\n"
        "        return False\n"
        "    revisions = options[4:]\n"
        "    return len(revisions) == 1 or (\n"
        "        len(revisions) == 3\n"
        "        and revisions[0] == '--end-of-options'\n"
        "        and revisions[-1] == '--'\n"
        "    )\n"
        "def assert_safe_worktree_attributes():\n"
        "    repository = args[:cursor]\n"
        "    try:\n"
        "        staged = subprocess.run(\n"
        "            [*trusted, *repository, 'ls-files', '--stage', '-z'],\n"
        "            check=True, capture_output=True, env=os.environ,\n"
        "        ).stdout\n"
        "        for entry in staged.split(b'\\0'):\n"
        "            if not entry.startswith(b'160000 '):\n"
        "                continue\n"
        "            _metadata, _separator, path = entry.partition(b'\\t')\n"
        "            display = os.fsdecode(path)\n"
        "            refuse(\n"
        "                f'trusted git wrapper refused gitlink at {display}'\n"
        "            )\n"
        "        listed = subprocess.run(\n"
        "            [*trusted, *repository, 'ls-files', '-co',\n"
        "             '--exclude-standard', '-z'],\n"
        "            check=True, capture_output=True, env=os.environ,\n"
        "        ).stdout\n"
        "        if not listed:\n"
        "            return\n"
        "        checked = subprocess.run(\n"
        "            [*trusted, *repository, 'check-attr', '-z', '--stdin',\n"
        "             '--all'],\n"
        "            input=listed, check=True, capture_output=True, env=os.environ,\n"
        "        ).stdout\n"
        "    except (OSError, subprocess.CalledProcessError) as error:\n"
        "        refuse(\n"
        "            'trusted git wrapper could not audit worktree attributes'\n"
        "        )\n"
        "    records = checked.split(b'\\0')\n"
        "    if records and records[-1] == b'':\n"
        "        records.pop()\n"
        "    if len(records) % 3:\n"
        "        refuse('trusted git wrapper received invalid attributes')\n"
        "    for index in range(0, len(records), 3):\n"
        "        path, attribute, value = records[index:index + 3]\n"
        "        if attribute not in {\n"
        "            b'crlf', b'eol', b'filter', b'ident', b'text',\n"
        "            b'working-tree-encoding',\n"
        "        }:\n"
        "            continue\n"
        "        display = os.fsdecode(path)\n"
        "        if attribute == b'filter':\n"
        "            refuse(\n"
        "                f'trusted git wrapper refused worktree filter for {display}'\n"
        "            )\n"
        "        attribute_display = os.fsdecode(attribute)\n"
        "        refuse(\n"
        "            'trusted git wrapper refused content-transforming attribute '\n"
        "            f'{attribute_display} for {display}'\n"
        "        )\n"
        "if worktree_sensitive():\n"
        "    assert_safe_worktree_attributes()\n"
        "if command == 'diff':\n"
        "    args[cursor + 1:cursor + 1] = ['--no-ext-diff', '--no-textconv']\n"
        "try:\n"
        "    os.execv(git, [*trusted, *args])\n"
        "except OSError as error:\n"
        "    refuse(f'trusted git wrapper could not run git: {error}')\n"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(wrapper, flags, 0o700)
    except FileExistsError as exc:
        raise SystemExit("trusted Git wrapper path already exists") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)
    wrapper.chmod(0o755)
    return wrapper


# Trusted-runtime identity attestation (encode#1147; extensible for #1158).
# The provisioned runtime is git-free, so the encoder cannot read its own Git
# identity at --apply time. When the caller supplies the encoder's clean source
# checkout, its commit, and its normalized origin, THIS root step verifies them
# and writes runtime-attestation.json into the interpreter prefix. --apply reads
# it (only under the trusted-runtime marker the signing supervisor sets) as the
# encoder identity. The file is a versioned envelope carrying an ``axiom_encode``
# sub-object; encode#1158 (pinned CLIs) will add a sibling member to the SAME
# file, so the CLI reader tolerates unknown siblings.
_RUNTIME_ATTESTATION_FILENAME = "runtime-attestation.json"
_RUNTIME_ATTESTATION_SCHEMA = "axiom-encode/trusted-runtime-attestation/v1"

# Moving either pin is a reviewed repository change.  The installer never asks
# npm for "latest" and the runtime disables update checks below.
_CODEX_CLI_VERSION = "0.159.0"
_CODEX_CLI_PINS = {
    ("darwin", "arm64"): {
        "url": "https://registry.npmjs.org/@openai/codex/-/codex-0.159.0-darwin-arm64.tgz",
        "member": "package/vendor/aarch64-apple-darwin/bin/codex",
        "archive_sha256": "36034ef21c4fd7992e3ca4d041dff869dbf8c5d742b68e5c9fad0c3636cf61ce",
        "sha256": "e89718aa1969bfc4a471277bdc4679a3a3529293de0a309909822dfd67ddb77a",
        "host_member": "package/vendor/aarch64-apple-darwin/bin/codex-code-mode-host",
        "host_sha256": "c83b50d881ea5153fa9855cad6763fd7f847b24e60931b26513311fed3f71fbd",
    },
    ("linux", "x64"): {
        "url": "https://registry.npmjs.org/@openai/codex/-/codex-0.159.0-linux-x64.tgz",
        "member": "package/vendor/x86_64-unknown-linux-musl/bin/codex",
        "archive_sha256": "27a80e1904c7337fe65d94f881779ba7700f42a8a87f3d06352b543b0115df98",
        "sha256": "d2752c52353401f7f6efbfcea68796f4f7a3d3e4769f5d1da53fa49d4856b72f",
        "host_member": "package/vendor/x86_64-unknown-linux-musl/bin/codex-code-mode-host",
        "host_sha256": "160c7ea08738447582821fbb2611ee016d6dd628853401bbc441767cb4e95ef8",
    },
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _install_pinned_codex_cli(
    destination: Path, archive: Path | None = None
) -> dict[str, str]:
    """Install the reviewed CLI and required tool host from one pinned archive."""

    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        machine = "arm64"
    elif machine in {"x86_64", "amd64"}:
        machine = "x64"
    pin = _CODEX_CLI_PINS.get((sys.platform, machine))
    if pin is None:
        raise SystemExit(
            f"refusing to provision: no reviewed Codex CLI pin for {sys.platform}/{machine}"
        )
    downloaded: Path | None = None
    if archive is None:
        descriptor, raw_path = tempfile.mkstemp(
            prefix="axiom-codex-cli-", suffix=".tgz"
        )
        os.close(descriptor)
        downloaded = Path(raw_path)
        try:
            with (
                urllib.request.urlopen(pin["url"], timeout=60) as response,
                downloaded.open("wb") as output,
            ):
                shutil.copyfileobj(response, output)
        except Exception as exc:
            downloaded.unlink(missing_ok=True)
            raise SystemExit(f"could not fetch pinned Codex CLI: {exc}") from exc
        archive = downloaded
    try:
        actual_archive = _sha256_file(archive)
        if actual_archive != pin["archive_sha256"]:
            raise SystemExit(
                "refusing to provision: pinned Codex CLI archive sha256 mismatch "
                f"(expected {pin['archive_sha256']}, got {actual_archive})"
            )
        try:
            with tarfile.open(archive, "r:gz") as bundle:
                bin_dir = destination / "bin"
                bin_dir.mkdir(mode=0o755, exist_ok=True)
                for name, member_key, digest_key in (
                    ("codex", "member", "sha256"),
                    ("codex-code-mode-host", "host_member", "host_sha256"),
                ):
                    if sum(m.name == pin[member_key] for m in bundle.getmembers()) != 1:
                        raise SystemExit(
                            "pinned Codex archive must contain each executable exactly once"
                        )
                    member = bundle.getmember(pin[member_key])
                    if not member.isfile() or member.issym() or member.islnk():
                        raise SystemExit(
                            "refusing pinned Codex archive member that is not a file"
                        )
                    source = bundle.extractfile(member)
                    if source is None:
                        raise SystemExit(
                            "pinned Codex archive lacks required executable"
                        )
                    target = bin_dir / name
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    if hasattr(os, "O_NOFOLLOW"):
                        flags |= os.O_NOFOLLOW
                    descriptor = os.open(target, flags, 0o755)
                    with os.fdopen(descriptor, "wb") as output:
                        shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
                    actual = _sha256_file(target)
                    if actual != pin[digest_key]:
                        target.unlink(missing_ok=True)
                        raise SystemExit(
                            f"refusing to provision: pinned Codex {name} sha256 mismatch "
                            f"(expected {pin[digest_key]}, got {actual})"
                        )
                    target.chmod(0o755)
        except (KeyError, tarfile.TarError) as exc:
            raise SystemExit(f"invalid pinned Codex CLI archive: {exc}") from exc
        config = {
            "schema": "axiom-encode/trusted-codex-cli/v2",
            "version": _CODEX_CLI_VERSION,
            "sha256": pin["sha256"],
            "path": str(bin_dir / "codex"),
            "code_mode_host_sha256": pin["host_sha256"],
            "code_mode_host_path": str(bin_dir / "codex-code-mode-host"),
        }
        config_path = destination / "codex-cli.json"
        config_path.write_text(json.dumps(config, sort_keys=True) + "\n")
        config_path.chmod(0o444)
        return config
    finally:
        if downloaded is not None:
            downloaded.unlink(missing_ok=True)


_ENCODER_PACKAGE_PATHSPEC = "src/axiom_encode"
# Code-owner-reviewed reviewed-RuleSpec admission records. They are data, not
# encoder code: exported verbatim from the attested commit into the root-owned
# runtime prefix, where promote-reviewed-candidate reads them.
_REVIEWED_RULESPEC_REFS_PATHSPEC = "data/reviewed-rulespec-refs"
_REVIEWED_RULESPEC_REFS_EXPORT = "reviewed-rulespec-refs"
# Files whose in-tree version must agree for the encoder to declare one version,
# and the paths whose change after a version bump is "unversioned encoder drift".
# Mirrors the invariant cli.py enforces in Git mode.
_ENCODER_VERSION_FILES = (
    "pyproject.toml",
    "src/axiom_encode/__init__.py",
    "uv.lock",
)
_ENCODER_VERSIONED_PREFIXES = ("src/axiom_encode/",)
_ENCODER_VERSIONED_FILES = frozenset({"pyproject.toml", "uv.lock"})
# Signing from the newest versioned main commit below an unversioned head.
# The same values as version_provenance.SIGNING_*; a test keeps them equal.
_SIGNING_WORKFLOW = ".github/workflows/targeted-signed-reencode.yml"
_SIGNING_MAX_BEHIND = 5
_SIGNING_MAX_AGE_SECONDS = 4 * 3600
_SIGNING_INERT_PREFIXES = ("tests/", "docs/", "changelog.d/")
_SIGNING_INERT_FILES = frozenset({"CHANGELOG.md", "README.md", "PROGRESS.md"})
# Versioned paths that must be equal at the encoder and workflow commits: a
# pending change to the signing lane itself closes signing until its bump.
_SIGNING_LANE_PREFIXES = ("src/axiom_encode/notary/",)
_SIGNING_LANE_FILES = frozenset(
    {
        "src/axiom_encode/version_provenance.py",
        "src/axiom_encode/reviewed_pr_admission.py",
        "src/axiom_encode/prepare_signed_backfill.py",
        "src/axiom_encode/reviewed_replacement_pin_cascade.py",
        "src/axiom_encode/reviewed_replacement_receipt.py",
        "src/axiom_encode/reviewed_replacement_admission.py",
        "src/axiom_encode/reviewed_replacement_run.py",
        "src/axiom_encode/stated_day.py",
        "src/axiom_encode/signing_broker.py",
        "src/axiom_encode/_trusted_signing_bootstrap.py",
    }
)
_GITHUB_REMOTE_PATTERNS = (
    r"https://github\.com/(?P<slug>[^/\s]+/[^/\s]+?)(?:\.git)?/?$",
    r"git@github\.com:(?P<slug>[^/\s]+/[^/\s]+?)(?:\.git)?$",
    r"ssh://git@github\.com/(?P<slug>[^/\s]+/[^/\s]+?)(?:\.git)?/?$",
)

# Command-line config that overrides ANY value the caller's repo config could
# carry, disabling every hook/driver git might otherwise EXECUTE while reading
# the repo. `-c` has the highest precedence, so a repo-local core.fsmonitor,
# hooksPath, clean/smudge/textconv driver, or external diff cannot fire.
_HARDENED_GIT_FLAGS = (
    "--no-pager",
    "-c",
    "core.commitGraph=false",
    "-c",
    "advice.graftFileDeprecated=false",
    "-c",
    "core.fsmonitor=",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "core.sshCommand=false",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "credential.helper=",
    "-c",
    "diff.external=/usr/bin/false",
    "-c",
    "log.showSignature=false",
    "-c",
    "submodule.recurse=false",
)


def _github_repository_identity(remote_url: str) -> str | None:
    """Return a credential-free canonical github.com/OWNER/REPO identity.

    Mirrors ``axiom_encode.harness.evals._github_repository_identity`` so the
    attestation records the SAME normalized origin form the CLI compares against.
    """

    value = remote_url.strip()
    for pattern in _GITHUB_REMOTE_PATTERNS:
        match = re.fullmatch(pattern, value)
        if match is not None:
            return f"github.com/{match.group('slug')}"
    return None


def _hardened_git_environment(home: Path) -> dict[str, str]:
    """A minimal environment that ignores every ambient/global/system Git config.

    No inherited ``GIT_*`` (proxy, ssh, askpass) crosses in, replace objects and
    lazy fetches are off, and ``HOME`` points at an empty root-owned directory so
    no ``~/.gitconfig`` is read.
    """

    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
        # An info/grafts file must not rewrite the history the version-bump
        # check reads, as in version_provenance and cli (axiom-encode#2048).
        "GIT_GRAFT_FILE": os.devnull,
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_OPTIONAL_LOCKS": "0",
    }


class _HardenedGitFailure(SystemExit):
    """A hardened git query failed: a refusal, never an answer to a question."""


def _hardened_git(
    trusted_git: Path,
    git_dir: Path,
    home: Path,
    *args: str,
    stdin: bytes | None = None,
    timeout: float | None = None,
) -> bytes:
    """Run one read-only, worktree-free Git query against a ROOT-OWNED git dir.

    Every invocation targets ``--git-dir`` only (never a worktree), so git never
    scans or materializes working-tree files and thus never runs a repo
    fsmonitor, clean/smudge filter, or textconv driver. The git dir is root-owned
    by construction, so ``safe.directory`` is unnecessary and is NOT set.
    """

    try:
        completed = subprocess.run(
            [
                str(trusted_git),
                *_HARDENED_GIT_FLAGS,
                "--git-dir",
                str(git_dir),
                *args,
            ],
            check=True,
            capture_output=True,
            input=stdin,
            env=_hardened_git_environment(home),
            timeout=timeout,
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        stderr = getattr(exc, "stderr", b"") or b""
        detail = (
            stderr.decode("utf-8", "replace").strip()
            if isinstance(stderr, bytes)
            else str(exc)
        )
        raise _HardenedGitFailure(
            f"refusing to provision: hardened git {' '.join(args)} failed: "
            f"{detail or exc}"
        ) from exc
    return completed.stdout


def _hardened_git_text(trusted_git: Path, git_dir: Path, home: Path, *args: str) -> str:
    return _hardened_git(trusted_git, git_dir, home, *args).decode("utf-8").strip()


def _own_encoder_git_directory(encoder_git_root: Path, staging: Path) -> Path:
    """Copy the caller checkout's ``.git`` into a fresh root-owned directory.

    Owning the objects and refs (instead of running git against the caller-owned,
    user-writable checkout with ``safe.directory=*``) removes BOTH the
    dubious-ownership refusal and the caller's ability to race the repository
    mid-provision. All subsequent git runs bare against this root-owned copy.
    """

    caller_git = encoder_git_root / ".git"
    if caller_git.is_symlink() or not caller_git.is_dir():
        raise SystemExit(
            f"refusing to provision: {encoder_git_root}/.git is not a plain "
            "directory (worktree/submodule gitfile pointers are not accepted)"
        )
    git_dir = staging / "encoder.git"
    # symlinks=True copies links AS links, never following one out of the tree
    # during the copy; bare git never materializes a worktree from them.
    shutil.copytree(caller_git, git_dir, symlinks=True)
    # The copy is owned by the provisioning identity (root in production); a
    # different owner would mean a hijacked staging path.
    if git_dir.stat().st_uid != os.geteuid():
        raise SystemExit(
            "refusing to provision: copied encoder git dir is not owned by the "
            f"provisioning identity: {git_dir}"
        )
    return git_dir


_ENCODER_VERSION_PATTERNS = {
    "pyproject.toml": re.compile(r'(?m)^version\s*=\s*"([^"]+)"\s*$'),
    "src/axiom_encode/__init__.py": re.compile(r'(?m)^__version__\s*=\s*"([^"]+)"\s*$'),
    "uv.lock": re.compile(
        r'(?ms)^\[\[package\]\]\s*^name\s*=\s*"axiom-encode"\s*^version\s*=\s*"([^"]+)"'
    ),
}


def _extract_pyproject_version(content: str) -> str | None:
    match = _ENCODER_VERSION_PATTERNS["pyproject.toml"].search(content)
    return match.group(1) if match else None


def _extract_package_init_version(content: str) -> str | None:
    match = _ENCODER_VERSION_PATTERNS["src/axiom_encode/__init__.py"].search(content)
    return match.group(1) if match else None


def _extract_uv_lock_version(content: str) -> str | None:
    block = _ENCODER_VERSION_PATTERNS["uv.lock"].search(content)
    return block.group(1) if block else None


def _encoder_versions_at_ref(
    trusted_git: Path, git_dir: Path, home: Path, ref: str
) -> dict[str, str | None]:
    """Return {pyproject, package, lock} versions declared at one commit."""

    def show(path: str) -> str:
        # Only a tree that was read and does not list the path is "absent".
        # A git failure propagates as a refusal: an unreadable version file
        # must never read as a missing one, which would make a versioned
        # commit look unversioned and let an older commit sign.
        listed = _hardened_git(
            trusted_git, git_dir, home, "ls-tree", "-z", "--full-tree", ref, "--", path
        )
        if not listed:
            return ""
        return _hardened_git_text(trusted_git, git_dir, home, "show", f"{ref}:{path}")

    return {
        "pyproject": _extract_pyproject_version(show("pyproject.toml")),
        "package": _extract_package_init_version(show("src/axiom_encode/__init__.py")),
        "lock": _extract_uv_lock_version(show("uv.lock")),
    }


def _snapshot_declared_version(
    trusted_git: Path, git_dir: Path, home: Path, commit: str
) -> str:
    """Return the single version pyproject/__init__/uv.lock all declare at commit.

    Fails closed unless all three are present and identical, so the recorded
    version provably comes from the attested tree (not a runtime __version__).
    """

    versions = _encoder_versions_at_ref(trusted_git, git_dir, home, commit)
    declared = versions["pyproject"]
    if not declared or any(value != declared for value in versions.values()):
        raise SystemExit(
            "refusing to provision: encoder version metadata at "
            f"{commit[:12]} is inconsistent or missing: {versions}"
        )
    return declared


def _parse_numeric_version(version: str) -> tuple[int, ...] | None:
    parts = version.split(".")
    if not parts or any(not re.fullmatch(r"\d+", part) for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _encoder_version_increased(
    current: dict[str, str | None], previous: dict[str, str | None]
) -> bool:
    current_version = current.get("pyproject")
    previous_version = previous.get("pyproject")
    if not current_version:
        return False
    if not previous_version:
        return True
    current_key = _parse_numeric_version(current_version)
    previous_key = _parse_numeric_version(previous_version)
    if current_key is None or previous_key is None:
        return current_version > previous_version
    return current_key > previous_key


def _is_encoder_versioned_path(path: str) -> bool:
    return path in _ENCODER_VERSIONED_FILES or path.startswith(
        _ENCODER_VERSIONED_PREFIXES
    )


def _require_snapshot_version_bump(
    trusted_git: Path, git_dir: Path, home: Path, commit: str
) -> str:
    """Preserve, against the attested snapshot, the invariant that no encoder
    file changed after the latest version bump (after the merge that landed it,
    see ``_version_counted_from``). Returns the bump commit.

    This is the same guard cli.py enforces in Git mode, run here at provision
    time against the root-owned history so the runtime does not re-derive it by
    fiat. It fails closed if the commit's history is too shallow to locate the
    bump (the workflow must check the encoder out with full history).
    """

    if (
        _hardened_git_text(
            trusted_git, git_dir, home, "rev-parse", "--is-shallow-repository"
        )
        == "true"
    ):
        raise SystemExit(
            "refusing to provision: encoder git dir is shallow; the version-bump "
            "invariant needs full history (check the encoder out with "
            "fetch-depth: 0)"
        )
    lines = _hardened_git_text(
        trusted_git,
        git_dir,
        home,
        "log",
        "--format=%H",
        commit,
        "--",
        *_ENCODER_VERSION_FILES,
    ).splitlines()
    # The same choice as version_provenance.latest_version_commit and cli's
    # _latest_axiom_encode_version_commit: prefer the bump to the version the
    # head declares, else the latest increase of any kind.
    head_version = _encoder_versions_at_ref(trusted_git, git_dir, home, commit).get(
        "pyproject"
    )
    version_commit: str | None = None
    fallback: str | None = None
    for candidate in (line.strip() for line in lines if line.strip()):
        current = _encoder_versions_at_ref(trusted_git, git_dir, home, candidate)
        if not current.get("pyproject") or not current.get("package"):
            continue
        parents = _hardened_git_text(
            trusted_git, git_dir, home, "rev-list", "--parents", "-n", "1", candidate
        ).split()
        if len(parents) > 1:  # a root commit that declares a version counts
            previous = _encoder_versions_at_ref(trusted_git, git_dir, home, parents[1])
            if not _encoder_version_increased(current, previous):
                continue
        if fallback is None:
            fallback = candidate
        if current.get("pyproject") == head_version:
            version_commit = candidate
            break
    version_commit = version_commit or fallback
    if not version_commit:
        raise SystemExit(
            "refusing to provision: no committed encoder version bump is reachable "
            f"from {commit[:12]} (check the encoder out with full history)"
        )
    counted_from = _version_counted_from(
        trusted_git, git_dir, home, commit, version_commit
    )
    unversioned = sorted(
        _encoder_changes(trusted_git, git_dir, home, counted_from, commit)
        | _main_history_unversioned(trusted_git, git_dir, home, commit, counted_from)
    )
    if unversioned:
        landed = (
            f", landed by {counted_from[:12]}" if counted_from != version_commit else ""
        )
        raise SystemExit(
            "refusing to provision: encoder files changed after the latest version "
            f"bump ({version_commit[:12]}{landed}) without a bump: {', '.join(unversioned)}"
        )
    return version_commit


def _snapshot_is_versioned(
    trusted_git: Path, git_dir: Path, home: Path, commit: str
) -> bool:
    """Whether ``commit`` declares one consistent version and passes the
    version-bump rule (version_provenance.unversioned_changes is empty).

    A git query that fails is not an answer: it must not make a newer commit
    look unversioned, which would let an older one sign. It propagates.
    """
    try:
        _snapshot_declared_version(trusted_git, git_dir, home, commit)
        _require_snapshot_version_bump(trusted_git, git_dir, home, commit)
    except _HardenedGitFailure:
        raise
    except SystemExit:
        return False
    return True


def _require_newest_versioned_commit(
    trusted_git: Path,
    git_dir: Path,
    home: Path,
    workflow_commit: str,
    encoder_commit: str,
    now: float | None = None,
) -> None:
    """Refuse unless ``encoder_commit`` (C) is the commit that a signed run of
    ``workflow_commit`` (H, the run's GITHUB_SHA) must execute.

    The same rule as version_provenance.signing_commit, read again here from
    the root-owned history: C is H when H is versioned. Otherwise C is the
    newest versioned commit of H's first-parent history, at most
    ``_SIGNING_MAX_BEHIND`` merges back; C and every first-parent commit after
    it are two-parent merges; the oldest merge after C is at most
    ``_SIGNING_MAX_AGE_SECONDS`` old; and H differs from C only in versioned
    paths and inert paths, so every script, Go source, data file and workflow
    that the run reads is H's own; and no signing-lane path differs.
    """

    if re.fullmatch(r"[0-9a-f]{40}", workflow_commit) is None:
        raise SystemExit(
            "refusing to provision: --workflow-commit is not a full 40-hex SHA: "
            f"{workflow_commit}"
        )

    def git(*args: str) -> str:
        return _hardened_git_text(trusted_git, git_dir, home, *args)

    try:
        resolved = git("rev-parse", "--verify", f"{workflow_commit}^{{commit}}")
    except SystemExit as exc:
        raise SystemExit(
            f"refusing to provision: {workflow_commit} is not a commit object in "
            "--encoder-git-root"
        ) from exc
    if resolved != workflow_commit:
        raise SystemExit(
            f"refusing to provision: {workflow_commit} is not a commit object in "
            "--encoder-git-root"
        )
    if not _snapshot_is_versioned(trusted_git, git_dir, home, encoder_commit):
        raise SystemExit(
            f"refusing to provision: encoder commit {encoder_commit[:12]} is not "
            "versioned"
        )
    if encoder_commit == workflow_commit:
        return
    chain = git(
        "rev-list",
        "--first-parent",
        f"--max-count={_SIGNING_MAX_BEHIND + 1}",
        workflow_commit,
    ).split()
    if encoder_commit not in chain:
        raise SystemExit(
            f"refusing to provision: encoder commit {encoder_commit[:12]} is not "
            f"within {_SIGNING_MAX_BEHIND} first-parent merges of the workflow "
            f"commit {workflow_commit[:12]}"
        )
    span = chain[: chain.index(encoder_commit) + 1]
    for newer in span[:-1]:
        if _snapshot_is_versioned(trusted_git, git_dir, home, newer):
            raise SystemExit(
                f"refusing to provision: {newer[:12]} is a newer versioned commit "
                f"than the encoder commit {encoder_commit[:12]}"
            )
    for member in span:
        if len(git("rev-list", "--parents", "-n", "1", member).split()) != 3:
            raise SystemExit(
                f"refusing to provision: {member[:12]} between the encoder and "
                "workflow commits is not a two-parent merge"
            )
    oldest_after = span[-2]
    committed = int(git("show", "-s", "--format=%ct", oldest_after))
    current = datetime.now(timezone.utc).timestamp() if now is None else now
    if current - committed < 0:
        raise SystemExit(
            f"refusing to provision: the first merge after the encoder commit "
            f"({oldest_after[:12]}) is dated in the future"
        )
    if current - committed > _SIGNING_MAX_AGE_SECONDS:
        raise SystemExit(
            f"refusing to provision: the first merge after the encoder commit "
            f"({oldest_after[:12]}) is older than "
            f"{_SIGNING_MAX_AGE_SECONDS // 3600} h; the version bump looks stalled"
        )
    changed = _hardened_git(
        trusted_git,
        git_dir,
        home,
        "diff",
        "--name-only",
        "--no-renames",
        "--ignore-submodules=none",
        "--no-relative",
        "-z",
        encoder_commit,
        workflow_commit,
    ).decode("utf-8")
    outside = sorted(
        path
        for path in changed.split("\0")
        if path
        and not _is_encoder_versioned_path(path)
        and path not in _SIGNING_INERT_FILES
        and not path.startswith(_SIGNING_INERT_PREFIXES)
    )
    if outside:
        raise SystemExit(
            "refusing to provision: non-versioned files changed between the "
            f"encoder commit {encoder_commit[:12]} and the workflow commit "
            f"{workflow_commit[:12]}: {', '.join(outside[:8])}"
        )

    lane = sorted(
        path
        for path in changed.split("\0")
        if path
        and (path in _SIGNING_LANE_FILES or path.startswith(_SIGNING_LANE_PREFIXES))
    )
    if lane:
        raise SystemExit(
            "refusing to provision: signing-lane files changed between the "
            f"encoder commit {encoder_commit[:12]} and the workflow commit "
            f"{workflow_commit[:12]}: {', '.join(lane[:8])}"
        )

    def workflow_blob(commit: str) -> str:
        try:
            return git("rev-parse", "--verify", f"{commit}:{_SIGNING_WORKFLOW}")
        except SystemExit as exc:
            raise SystemExit(
                f"refusing to provision: {_SIGNING_WORKFLOW} is absent at {commit[:12]}"
            ) from exc

    if workflow_blob(encoder_commit) != workflow_blob(workflow_commit):
        raise SystemExit(
            f"refusing to provision: {_SIGNING_WORKFLOW} differs between the "
            f"encoder commit {encoder_commit[:12]} and the workflow commit "
            f"{workflow_commit[:12]}"
        )


def _first_parent_pyproject_versions(
    trusted_git: Path, git_dir: Path, home: Path, commit: str
) -> list[tuple[str, str | None]]:
    """(commit, pyproject version) for each first-parent commit of ``commit``
    that changed pyproject.toml against its first parent, newest first."""
    commits = _hardened_git_text(
        trusted_git,
        git_dir,
        home,
        "log",
        "--first-parent",
        "--format=%H",
        commit,
        "--",
        "pyproject.toml",
    ).split()
    if not commits:
        return []
    data = _hardened_git(
        trusted_git,
        git_dir,
        home,
        "cat-file",
        "--batch",
        stdin="".join(f"{each}:pyproject.toml\n" for each in commits).encode(),
    )
    offset, history = 0, []
    for each in commits:
        end = data.index(b"\n", offset)
        header = data[offset:end].decode().split()
        offset = end + 1
        version = None
        if len(header) == 3:
            size = int(header[2])
            if header[1] == "blob":
                version = _extract_pyproject_version(
                    data[offset : offset + size].decode("utf-8", "replace")
                )
            offset += size + 1
        elif _hardened_git(
            trusted_git,
            git_dir,
            home,
            "ls-tree",
            "--full-tree",
            each,
            "--",
            "pyproject.toml",
        ):
            # "missing", but the tree lists it: the repository lacks the object.
            # That is a failure, not "declares no version"; the read refuses.
            _hardened_git(
                trusted_git, git_dir, home, "cat-file", "-e", f"{each}:pyproject.toml"
            )
        history.append((each, version))
    return history


def _first_parent_arrival(
    history: list[tuple[str, str | None]], version: str | None
) -> str | None:
    """The oldest first-parent commit at which main came to declare ``version``.
    ``history`` is newest first, so walk it from the end."""
    for index, (each, declared) in reversed(list(enumerate(history))):
        if declared != version:
            continue
        older = history[index + 1][1] if index + 1 < len(history) else None
        if older != version:
            return each
    return None


def _version_counted_from(
    trusted_git: Path, git_dir: Path, home: Path, commit: str, version_commit: str
) -> str:
    """version_provenance.counted_from on the root-owned history: the bump, or
    the merge that brought it to main when that merge is exactly a bump.

    A pull request that lands between the main head a bump was written on and
    the bump's merge is part of the state that the version names on main. Only
    a merge on the published main that GitHub made for the bump App's pull
    request counts: a private branch that merges the bump's commit gets no
    version from it.
    """
    version = _encoder_versions_at_ref(trusted_git, git_dir, home, commit).get(
        "pyproject"
    )
    arrival = _first_parent_arrival(
        _first_parent_pyproject_versions(trusted_git, git_dir, home, commit), version
    )
    if (
        arrival is not None
        and arrival != version_commit
        and _encoder_changes(trusted_git, git_dir, home, version_commit, arrival)
        and _is_the_apps_landing(trusted_git, git_dir, home, arrival)
        and _lands_exactly_the_bump(trusted_git, git_dir, home, arrival, version_commit)
        and _is_published(trusted_git, home, arrival)
    ):
        return arrival
    return version_commit


# The same values as in version_provenance; a test keeps them equal.
_PUBLISHED_REPOSITORY = "https://github.com/TheAxiomFoundation/axiom-encode"
_PUBLISHED_READ_SECONDS = 60
_FETCH_PUBLISHED_MAIN = (
    "fetch",
    "--quiet",
    "--no-tags",
    "--no-write-fetch-head",
    "--no-auto-maintenance",
    "--filter=tree:0",
)


def _is_published(trusted_git: Path, home: Path, commit: str) -> bool:
    """version_provenance._is_published: whether ``commit`` is on the
    first-parent line of main as GitHub has it now. Nothing of the copied
    repository is read. False when GitHub cannot be read."""
    with tempfile.TemporaryDirectory(dir=home.parent) as directory:
        empty = Path(directory) / "published.git"
        _hardened_git(
            trusted_git, empty, home, "init", "--quiet", "--bare", "--template="
        )
        try:
            _hardened_git(
                trusted_git,
                empty,
                home,
                *_FETCH_PUBLISHED_MAIN,
                _PUBLISHED_REPOSITORY,
                "+refs/heads/main:refs/axiom/checked-main",
                timeout=_PUBLISHED_READ_SECONDS,
            )
        except _HardenedGitFailure as failure:
            print(
                "the encoder version counts from its bump's own commit, because "
                f"GitHub's main could not be read: {failure}",
                file=sys.stderr,
            )
            return False
        line = _hardened_git_text(
            trusted_git,
            empty,
            home,
            "rev-list",
            "--first-parent",
            "refs/axiom/checked-main",
        )
    return commit in line.split()


_BUMP_MERGE_IDENTITIES = [
    b"author axiom-encoder-version-bump[bot] "
    b"<353372766+axiom-encoder-version-bump[bot]@users.noreply.github.com>",
    b"committer GitHub <noreply@github.com>",
]
# The key that signs GitHub's own commits (https://github.com/web-flow.gpg), as
# its RSA modulus; the exponent is 65537. Fingerprint
# 968479A1AFF927E37D1A566BB5690EEEBB952194. After a key change no merge verifies
# and the rule is the old one, until a reviewed change pins the new key. Keep
# this one then: the landings that it signed stay on main.
_GITHUB_KEY_MODULUS = int(
    "b237ee2f88540ce904282abd00d96d2b19d3286d3270399b28d903e97b06f206cb8bdeb356e4e987"
    "ad6c170213ca36a508c8ecddabc3284b1a134eea8b92ca1a862c442ff5f69f284e07147d1a4633fe"
    "823d4779d870b45a150a1226855f3adeb5a2990b5336d601e8696e04fc10a967f09b0436ad3ed270"
    "e55908b487643da069aa960573b24c26559f0b7b2bf8320ee137ab30c99ee6a197e49290f9f94ed9"
    "d9756eac2ce44927e0e336f694c44b268b3678201cef8f440ac5f4b7b3817ed17e62a8232178b15e"
    "c9b646b52abd4e3b3a43ad65e021bc061e9db0b7a6bf4585ae4dc6805411afb5d4c2bd5ba39c461c"
    "2fc55094acc511e854d26720bffd5a574d3b6b4653aaa54e7018c6cfdf3a67f607aa3970a5f2b17b"
    "fb58003c6fe8f901504c1b1512bbb08b8256a20890b90c8ec0022515effb76f6b15991a9bffc96db"
    "e2f782e2fbc5a1ca1551ac6b28658ad410e576be3f589280a4970f245e09b5a8b5fa807a6a4fc922"
    "36e4b1e1dd271723a3607474ab481685a23c007e0c5b3d3110e9a748b0a1c24287eb9cbacd6b750e"
    "7860c688e38ad1a615de38840c6028b9ab6435fdaaf39128b23d5ff65682a801f760b243edd7129d"
    "ed620a12b9a914c1c8cbc8c9e483d0d6cd9d5305386a57c92c96b4a6f695da6ef00581409b09b3d1"
    "66601716006040da9a7e2316829faac120722c51515137c39564ab04b01916cb",
    16,
)
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def _is_the_apps_landing(
    trusted_git: Path, git_dir: Path, home: Path, commit: str
) -> bool:
    """version_provenance._is_the_apps_landing: whether GitHub made this merge
    for the bump App's pull request, by its signature over the author."""
    raw = _hardened_git(trusted_git, git_dir, home, "cat-file", "commit", commit)
    identities = [
        line.rsplit(b" ", 2)[0]
        for line in raw.split(b"\n\n", 1)[0].split(b"\n")
        if line.startswith((b"author ", b"committer "))
    ]
    return identities == _BUMP_MERGE_IDENTITIES and _signed_by_github(raw)


def _signed_by_github(commit: bytes) -> bool:
    """Whether GitHub's pinned key signed this raw commit object.

    Reads only the form that GitHub writes: one ``gpgsig`` header with one
    OpenPGP version 4 packet, RSA with SHA-256 over the commit without that
    header. The RSA result must equal the complete expected padding and digest.
    Anything else, readable or not, is not GitHub's signature.
    """
    header, separator, message = commit.partition(b"\n\n")
    kept: list[bytes] = []
    armor: list[bytes] = []
    signatures = 0
    target = kept
    for line in header.split(b"\n"):
        if not line.startswith(b" "):
            signed = line.startswith(b"gpgsig ")
            signatures += signed
            target = armor if signed else kept
        target.append(line)
    if signatures != 1 or b" " not in armor:
        return False
    encoded = []
    for line in armor[armor.index(b" ") + 1 :]:
        if line.startswith((b" =", b" -")):
            break
        encoded.append(line[1:])
    try:
        packet = base64.b64decode(b"".join(encoded), validate=True)
    except ValueError:
        return False
    body = packet[3:]
    if (
        len(body) < 6
        or packet[0] != 0xC2  # a signature packet with a two-byte length
        or not 192 <= packet[1] < 224
        or ((packet[1] - 192) << 8) + packet[2] + 192 != len(body)
        or body[:4] != b"\x04\x00\x01\x08"  # version 4, a document, RSA, SHA-256
    ):
        return False
    hashed_end = 6 + int.from_bytes(body[4:6], "big")
    unhashed = int.from_bytes(body[hashed_end : hashed_end + 2], "big")
    # Two bytes of the digest and the bit count precede the RSA value.
    value = int.from_bytes(body[hashed_end + 2 + unhashed + 4 :], "big")
    if value >= _GITHUB_KEY_MODULUS:
        return False
    digest = hashlib.sha256(
        b"\n".join(kept)
        + separator
        + message
        + body[:hashed_end]
        + b"\x04\xff"
        + hashed_end.to_bytes(4, "big")
    ).digest()
    suffix = b"\x00" + _SHA256_DIGEST_INFO + digest
    size = (_GITHUB_KEY_MODULUS.bit_length() + 7) // 8
    expected = b"\x00\x01" + b"\xff" * (size - 2 - len(suffix)) + suffix
    return pow(value, 65537, _GITHUB_KEY_MODULUS) == int.from_bytes(expected, "big")


def _lands_exactly_the_bump(
    trusted_git: Path, git_dir: Path, home: Path, merge: str, bump: str
) -> bool:
    """The four conditions of version_provenance._bump_landing_refusal, with
    ``bump`` as the merged head."""

    def git(*args: str) -> str:
        return _hardened_git_text(trusted_git, git_dir, home, *args)

    def parents(each: str) -> list[str]:
        return git("rev-list", "--parents", "-n", "1", each).split()[1:]

    def raw_diff(old: str, new: str) -> dict[str, tuple[str, ...]]:
        fields = (
            _hardened_git(
                trusted_git,
                git_dir,
                home,
                "diff",
                "--raw",
                "-z",
                "--no-abbrev",
                "--no-renames",
                "--ignore-submodules=none",
                "--no-relative",
                "--no-ext-diff",
                "--no-textconv",
                old,
                new,
            )
            .decode("utf-8", "surrogateescape")
            .split("\0")
        )
        return {
            fields[index + 1]: tuple(fields[index].lstrip(":").split())
            for index in range(0, len(fields) - 1, 2)
        }

    merged = parents(merge)
    if len(merged) != 2 or merged[1] != bump:
        return False
    base = merged[0]
    starts = parents(bump)
    if len(starts) != 1:
        return False
    if starts[0] not in git("rev-list", "--first-parent", base).split():
        return False
    bumped = raw_diff(starts[0], bump)
    if set(bumped) != {*_ENCODER_VERSION_FILES, "CHANGELOG.md"}:
        return False
    if any(
        len(entry) != 5 or (*entry[:2], entry[4]) != ("100644", "100644", "M")
        for entry in bumped.values()
    ):
        return False
    if raw_diff(base, merge) != bumped:
        return False

    def content(oid: str) -> str:
        return _hardened_git(
            trusted_git, git_dir, home, "cat-file", "blob", oid
        ).decode("utf-8")

    try:
        texts = {
            path: (content(bumped[path][2]), content(bumped[path][3]))
            for path in _ENCODER_VERSION_PATTERNS
        }
    except UnicodeDecodeError:
        return False
    declared = _extract_pyproject_version(texts["pyproject.toml"][1])
    if not declared:
        return False
    for path, pattern in _ENCODER_VERSION_PATTERNS.items():
        old, new = texts[path]
        match = pattern.search(old)
        if match is None:
            return False
        if old[: match.start(1)] + declared + old[match.end(1) :] != new:
            return False
    return True


def _main_history_unversioned(
    trusted_git: Path, git_dir: Path, home: Path, commit: str, version_commit: str
) -> set[str]:
    """The two first-parent rules of version_provenance.main_history_changes
    (axiom-encode#2051 review), on the root-owned history.

    If main declared a numeric version on its first-parent line, a nonnumeric
    head or a head below the highest numeric declaration needs a bump of the
    version files. Encoder changes after main first reached the head's version
    at a different commit from the latest bump also need a bump.
    """
    history = _first_parent_pyproject_versions(trusted_git, git_dir, home, commit)
    current = _encoder_versions_at_ref(trusted_git, git_dir, home, commit).get(
        "pyproject"
    )
    unversioned: set[str] = set()
    keys = [
        key
        for _, version in history
        if version and (key := _parse_numeric_version(version)) is not None
    ]
    current_key = _parse_numeric_version(current) if current else None
    # A head version that is not numeric reads as below every numeric one.
    if keys and (current_key is None or max(keys) > current_key):
        unversioned.update(_ENCODER_VERSION_FILES)
    arrival = _first_parent_arrival(history, current)
    if arrival is not None and arrival != version_commit:
        unversioned |= _encoder_changes(trusted_git, git_dir, home, arrival, commit)
    return unversioned


def _encoder_changes(
    trusted_git: Path, git_dir: Path, home: Path, base: str, commit: str
) -> set[str]:
    """The versioned paths that differ between two commits.

    Deletions and both sides of a move count, and -z keeps non-ASCII names
    unquoted, so no encoder change escapes the prefix test (axiom-encode#2048).
    """
    changed = _hardened_git(
        trusted_git,
        git_dir,
        home,
        "diff",
        "--name-only",
        "--no-renames",
        "--diff-filter=ACDMRT",
        "-z",
        base,
        commit,
    )
    return {
        path
        for path in changed.decode("utf-8").split("\0")
        if path and _is_encoder_versioned_path(path)
    }


def _export_encoder_package(
    trusted_git: Path, git_dir: Path, home: Path, commit: str, staging: Path
) -> Path:
    """Export the tracked ``src/axiom_encode`` tree at ``commit`` into a
    root-owned directory by reading raw tree objects.

    Deliberately NOT ``git archive``: archive honors in-tree ``.gitattributes``.
    ``export-subst`` would expand ``$Format:...$`` from the COMMIT MESSAGE into a
    module (arbitrary code at encoder import, inside the signing runtime) while
    ``git show``/``cat-file`` — and therefore the version binding — see the
    benign unexpanded template; ``export-ignore`` would silently drop a module.
    No git config disables either. ``ls-tree`` enumerates the exact tree objects
    and ``cat-file blob`` returns their raw bytes with ZERO attribute processing,
    so every tracked blob is emitted verbatim and export-ignore cannot hide one.
    Committed symlinks and gitlinks are refused rather than materialized.
    """

    listing = _hardened_git(
        trusted_git,
        git_dir,
        home,
        "ls-tree",
        "-r",
        "-z",
        commit,
        "--",
        _ENCODER_PACKAGE_PATHSPEC,
    )
    export_root = staging / "encoder-snapshot"
    export_root.mkdir()
    package = export_root / _ENCODER_PACKAGE_PATHSPEC
    package_root = package.resolve()
    entries = [entry for entry in listing.split(b"\0") if entry]
    if not entries:
        raise SystemExit(
            f"refusing to provision: {commit[:12]} has no tracked "
            f"{_ENCODER_PACKAGE_PATHSPEC} package"
        )
    for entry in entries:
        # `-z` emits raw (unquoted) "<mode> <type> <oid>\t<path>" records.
        meta, separator, raw_path = entry.partition(b"\t")
        fields = meta.split(b" ")
        if separator != b"\t" or len(fields) != 3:
            raise SystemExit(
                f"refusing to provision: malformed ls-tree entry: {entry!r}"
            )
        mode = fields[0].decode("ascii", "replace")
        object_type = fields[1]
        oid = fields[2].decode("ascii", "replace")
        relative = os.fsdecode(raw_path)
        if mode == "120000":
            raise SystemExit(
                "refusing to provision: encoder tree contains a committed symlink "
                f"at {relative}; refusing to materialize it"
            )
        if mode == "160000":
            raise SystemExit(
                "refusing to provision: encoder tree contains a committed "
                f"gitlink/submodule at {relative}; refusing to materialize it"
            )
        if object_type != b"blob" or mode not in ("100644", "100755"):
            raise SystemExit(
                "refusing to provision: unsupported encoder tree entry "
                f"{mode} {object_type!r} at {relative}"
            )
        if re.fullmatch(r"[0-9a-f]{40,64}", oid) is None:
            raise SystemExit(
                f"refusing to provision: malformed object id for {relative}: {oid}"
            )
        # ls-tree paths are already inside the pathspec, but normalize and confirm
        # containment as defense-in-depth against any traversal component.
        destination = (export_root / relative).resolve()
        if not destination.is_relative_to(package_root):
            raise SystemExit(
                f"refusing to provision: encoder tree path escapes the package: "
                f"{relative}"
            )
        blob = _hardened_git(trusted_git, git_dir, home, "cat-file", "blob", oid)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(blob)
        if mode == "100755":
            destination.chmod(0o755)
    if package.is_symlink() or not package.is_dir():
        raise SystemExit(
            f"refusing to provision: {commit[:12]} has no tracked "
            f"{_ENCODER_PACKAGE_PATHSPEC} package"
        )
    return package


def _export_reviewed_rulespec_refs(
    trusted_git: Path, git_dir: Path, home: Path, commit: str, staging: Path
) -> Path:
    """Export the tracked admission records at ``commit`` with raw tree reads.

    Only regular non-executable blobs are materialized (mode 0644); a symlink,
    gitlink, executable or escaping path refuses provisioning. A commit without
    records yields an empty directory, which admits no reviewed head. The
    strict record loader validates layout and content at promotion time.
    """

    listing = _hardened_git(
        trusted_git,
        git_dir,
        home,
        "ls-tree",
        "-r",
        "-z",
        commit,
        "--",
        _REVIEWED_RULESPEC_REFS_PATHSPEC,
    )
    export_root = staging / _REVIEWED_RULESPEC_REFS_EXPORT
    export_root.mkdir(mode=0o755)
    export_root.chmod(0o755)
    resolved_root = export_root.resolve()
    prefix = _REVIEWED_RULESPEC_REFS_PATHSPEC + "/"
    for entry in (entry for entry in listing.split(b"\0") if entry):
        meta, separator, raw_path = entry.partition(b"\t")
        fields = meta.split(b" ")
        if separator != b"\t" or len(fields) != 3:
            raise SystemExit(
                f"refusing to provision: malformed ls-tree entry: {entry!r}"
            )
        mode = fields[0].decode("ascii", "replace")
        oid = fields[2].decode("ascii", "replace")
        relative = os.fsdecode(raw_path)
        if (
            fields[1] != b"blob"
            or mode != "100644"
            or re.fullmatch(r"[0-9a-f]{40,64}", oid) is None
            or not relative.startswith(prefix)
        ):
            raise SystemExit(
                "refusing to provision: unsupported reviewed RuleSpec record "
                f"tree entry {mode} {fields[1]!r} at {relative}"
            )
        parts = relative[len(prefix) :].split("/")
        destination = export_root.joinpath(*parts)
        if any(part in {"", ".", ".."} for part in parts) or not (
            destination.resolve().is_relative_to(resolved_root)
        ):
            raise SystemExit(
                "refusing to provision: reviewed RuleSpec record path escapes "
                f"its root: {relative}"
            )
        blob = _hardened_git(trusted_git, git_dir, home, "cat-file", "blob", oid)
        for parent in reversed(destination.relative_to(export_root).parents):
            directory = export_root / parent
            if not directory.exists():
                directory.mkdir(mode=0o755)
                directory.chmod(0o755)
        destination.write_bytes(blob)
        destination.chmod(0o644)
    return export_root


def _tree_hash_update(hasher: "hashlib._Hash", relative_path: str, raw: bytes) -> None:
    relative_bytes = relative_path.encode("utf-8")
    hasher.update(len(relative_bytes).to_bytes(8, "big"))
    hasher.update(relative_bytes)
    hasher.update(len(raw).to_bytes(8, "big"))
    hasher.update(raw)


def _deterministic_package_tree_sha256(package: Path) -> str:
    """Replicate ``axiom_encode.harness.evals._deterministic_tree_identity``'s
    directory digest so the attestation records the SAME ``tree_sha256`` the CLI
    computes over the running package at apply time (byte-binding).

    Identical algorithm: domain-separated ``axiom-eval-tree-v1\\0`` seed, sorted
    walk that never follows symlinks, ``__pycache__`` excluded, symlinks and
    non-regular files rejected, and each ``<relpath>``/``<bytes>`` pair framed
    with 8-byte big-endian lengths. The provisioner cannot import the module
    (``-I -S`` standalone), so this mirror is kept in lockstep with it.
    """

    root = package.resolve()
    hasher = hashlib.sha256(b"axiom-eval-tree-v1\0")
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        retained: list[str] = []
        for name in sorted(directory_names):
            if name == "__pycache__":
                continue
            if (directory_path / name).is_symlink():
                raise SystemExit(
                    "refusing to provision: package tree contains a directory "
                    f"symlink: {directory_path / name}"
                )
            retained.append(name)
        directory_names[:] = retained
        for name in sorted(file_names):
            path = directory_path / name
            if path.is_symlink():
                raise SystemExit(
                    f"refusing to provision: package tree contains a file symlink: "
                    f"{path}"
                )
            if not path.is_file():
                raise SystemExit(
                    f"refusing to provision: package tree contains a non-regular "
                    f"file: {path}"
                )
            _tree_hash_update(
                hasher, path.relative_to(root).as_posix(), path.read_bytes()
            )
    return hasher.hexdigest()


def _overlay_encoder_package(runtime: Path, package: Path) -> Path:
    """Replace the runtime's ``axiom_encode`` with the attested snapshot bytes.

    This is what makes the executing package provably the attested commit: the
    caller-supplied ``--site-packages`` provides only third-party dependencies;
    the encoder itself comes from a raw ``ls-tree``+``cat-file`` export of the
    verified commit. Returns the installed package directory.
    """

    site_packages = (
        runtime
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if not site_packages.is_dir():
        raise SystemExit(
            f"refusing to provision: runtime site-packages missing at {site_packages}"
        )
    target = site_packages / "axiom_encode"
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    shutil.copytree(package, target, symlinks=True)
    # The attested tree carries no startup hooks, but re-run the purge over it so
    # the same guarantee the staged tree got also covers the overlaid package.
    _purge_startup_carriers(target)
    return target


PROGRAM_RULES_ENGINE_DIRECTORY = "program-rules-engine"
PROGRAM_RULES_ENGINE_BINARY = "axiom-rules-engine"
_ENGINE_BINDING_RECEIPT_SUFFIX = ".provenance.json"
_MAX_PROGRAM_ENGINE_BYTES = 512 * 1024 * 1024
_MAX_ENGINE_RECEIPT_BYTES = 64 * 1024


def _read_regular_file(path: Path, *, max_bytes: int, label: str) -> bytes:
    """Bytes of one regular file, bounded, without blocking or following a link.

    Opened ``O_NONBLOCK | O_NOFOLLOW``, so a FIFO or a device cannot block
    the provision before the descriptor is checked; anything but a regular
    file refuses before a byte is read.
    """

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise SystemExit(
            f"refusing to provision: cannot open {label} {path}: {exc}"
        ) from exc
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise SystemExit(f"refusing to provision: {label} is not a regular file")
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise SystemExit(f"refusing to provision: {label} exceeds its byte bound")
    return raw


def _verify_program_rules_engine(binary: Path, commit: str) -> tuple[bytes, str]:
    """The program engine's bytes and sha256, verified before anything is staged.

    The program engine (``axiom_artifact_rules_engine_ref``) compiles the
    composed programs that rulespec-us publishes; the validation engine cannot
    compile all of them (see ``docs/reviewed-replacement-cross-jurisdiction.md``,
    "Engines"). The binary must carry the ``engine-bind`` receipt that names
    ``commit`` and the binary's exact sha256. The bytes read here are the bytes
    installed later: the source path is not read again.
    """

    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise SystemExit(
            "refusing to provision: --program-rules-engine-commit must be a full "
            "lowercase 40-hex commit"
        )
    raw = _read_regular_file(
        binary, max_bytes=_MAX_PROGRAM_ENGINE_BYTES, label="program engine"
    )
    digest = hashlib.sha256(raw).hexdigest()
    receipt_raw = _read_regular_file(
        binary.with_name(binary.name + _ENGINE_BINDING_RECEIPT_SUFFIX),
        max_bytes=_MAX_ENGINE_RECEIPT_BYTES,
        label="program engine receipt",
    )
    try:
        receipt = json.loads(receipt_raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise SystemExit(
            f"refusing to provision: the program engine receipt is not JSON: {exc}"
        ) from exc
    if (
        not isinstance(receipt, dict)
        or receipt.get("engine_commit") != commit
        or receipt.get("binary_sha256") != digest
    ):
        raise SystemExit(
            "refusing to provision: the program engine receipt does not bind "
            "this commit and these binary bytes"
        )
    return raw, digest


def _install_program_rules_engine(
    runtime: Path, raw: bytes, digest: str, commit: str
) -> dict[str, str]:
    """Install verified engine bytes inside the protected runtime tree.

    ``<runtime>/program-rules-engine/axiom-rules-engine``: the runtime prefix
    is the tree the signing supervisor validates at every start
    (``validateTrustedTree``: root ownership of every entry and ancestor, no
    group or other write, no setuid, setgid or sticky bit, no writable ACL,
    no symlink, no special file), so the engine needs no second trust policy.
    The copy is hashed again; any failure removes the new directory.
    """

    directory = runtime / PROGRAM_RULES_ENGINE_DIRECTORY
    if directory.exists() or directory.is_symlink():
        raise SystemExit(f"refusing to provision: {directory} already exists")
    directory.mkdir(mode=0o755)
    try:
        installed = directory / PROGRAM_RULES_ENGINE_BINARY
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(installed, flags, 0o555)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(installed, 0o555)
        copied = _read_regular_file(
            installed,
            max_bytes=_MAX_PROGRAM_ENGINE_BYTES,
            label="installed program engine",
        )
        if hashlib.sha256(copied).hexdigest() != digest:
            raise SystemExit(
                "refusing to provision: the installed program engine differs"
            )
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return {"commit": commit, "sha256": digest, "path": str(installed)}


def _publish_runtime_attestation(
    runtime: Path,
    encoder_origin_repository: str,
    encoder_commit: str,
    declared_version: str,
    package_tree_sha256: str,
    codex_cli: dict[str, str] | None = None,
    reviewed_pr_admission: dict | None = None,
    workflow_commit: str | None = None,
    program_rules_engine: dict[str, str] | None = None,
    reviewed_replacement: tuple[dict, dict] | None = None,
) -> Path:
    """Atomically publish the attestation into a root-owned prefix, fail-closed.

    The containing directory must be root-owned and is stripped of group/other
    write first. The file is created with ``O_EXCL | O_NOFOLLOW`` (a pre-placed
    inode or symlink at the predictable path aborts the provision), written and
    fsync'd, then pinned 0444. A retained write descriptor on a pre-existing
    inode cannot survive this because the inode is created fresh here.
    """

    metadata = runtime.stat()
    # Owned by the provisioning identity (root in production); a foreign owner
    # would mean the prefix was pre-seeded by someone else.
    if metadata.st_uid != os.geteuid():
        raise SystemExit(
            "refusing to provision: runtime prefix is not owned by the "
            f"provisioning identity: {runtime}"
        )
    runtime.chmod(metadata.st_mode & ~(stat.S_IWGRP | stat.S_IWOTH))
    path = runtime / _RUNTIME_ATTESTATION_FILENAME
    attestation = {
        "schema": _RUNTIME_ATTESTATION_SCHEMA,
        "provisioned_at": datetime.now(timezone.utc).isoformat(),
        "axiom_encode": {
            "origin_repository": encoder_origin_repository,
            "commit": encoder_commit,
            "version": declared_version,
            "package_tree_sha256": package_tree_sha256,
        },
    }
    if codex_cli is not None:
        attestation["codex_cli"] = {
            "version": codex_cli["version"],
            "sha256": codex_cli["sha256"],
            "code_mode_host_sha256": codex_cli["code_mode_host_sha256"],
        }
    if reviewed_pr_admission is not None:
        attestation["reviewed_pr_admission"] = reviewed_pr_admission
    if workflow_commit is not None:
        # The run's GITHUB_SHA. It differs from axiom_encode.commit when the
        # run signs from the newest versioned commit below an unversioned main
        # head; a run-scoped admission names this commit.
        attestation["workflow_commit"] = workflow_commit
    if program_rules_engine is not None:
        # Only when the run provisions it: without it the attestation is
        # byte-for-byte what it was before this member existed.
        attestation["program_rules_engine"] = dict(program_rules_engine)
    if reviewed_replacement is not None:
        # Only for a run the replacement preflight admitted: the six members
        # the writer reads, and the whole run admission for the publication
        # recheck. Every other attestation is byte-for-byte what it was.
        member, run_admission = reviewed_replacement
        attestation["reviewed_replacement_admission"] = member
        attestation["reviewed_replacement_run"] = run_admission
    payload = json.dumps(attestation, indent=2, sort_keys=True) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o444)
    except FileExistsError as exc:
        raise SystemExit(
            f"refusing to provision: attestation path already exists: {path}"
        ) from exc
    except OSError as exc:
        raise SystemExit(
            f"refusing to provision: cannot create attestation safely at {path}: {exc}"
        ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(path, 0o444)
    return path


def _verify_and_export_encoder_snapshot(
    trusted_git: Path,
    encoder_git_root: Path,
    encoder_commit: str,
    encoder_origin_repository: str,
    staging: Path,
    workflow_commit: str | None = None,
) -> tuple[str, Path]:
    """Own the encoder git dir, verify the attested commit, and export its
    tracked ``src/axiom_encode``. Returns (declared_version, package_path).

    With ``workflow_commit`` (the run's GITHUB_SHA), the attested commit must
    also be the newest versioned commit of that run's main history."""

    if re.fullmatch(r"[0-9a-f]{40}", encoder_commit) is None:
        raise SystemExit(
            "refusing to provision: --encoder-commit is not a full 40-hex SHA: "
            f"{encoder_commit}"
        )
    if re.fullmatch(r"github\.com/[^/\s]+/[^/\s]+", encoder_origin_repository) is None:
        raise SystemExit(
            "refusing to provision: --encoder-origin-repository is not a canonical "
            f"github.com/OWNER/REPO identity: {encoder_origin_repository}"
        )
    try:
        root = encoder_git_root.resolve(strict=True)
    except OSError as exc:
        raise SystemExit(
            f"refusing to provision: --encoder-git-root does not exist: "
            f"{encoder_git_root} ({exc})"
        ) from exc
    home = staging / "git-home"
    home.mkdir()
    git_dir = _own_encoder_git_directory(root, staging)
    try:
        resolved = _hardened_git_text(
            trusted_git,
            git_dir,
            home,
            "rev-parse",
            "--verify",
            f"{encoder_commit}^{{commit}}",
        )
    except SystemExit as exc:
        raise SystemExit(
            f"refusing to provision: {encoder_commit} is not a commit object in "
            "--encoder-git-root"
        ) from exc
    if resolved != encoder_commit:
        raise SystemExit(
            f"refusing to provision: {encoder_commit} is not a commit object in "
            "--encoder-git-root"
        )
    head = _hardened_git_text(trusted_git, git_dir, home, "rev-parse", "HEAD")
    if head != encoder_commit:
        raise SystemExit(
            f"refusing to provision: --encoder-git-root HEAD {head} does not match "
            f"--encoder-commit {encoder_commit}"
        )
    try:
        remote_url = _hardened_git_text(
            trusted_git, git_dir, home, "config", "--get", "remote.origin.url"
        )
    except SystemExit:
        remote_url = ""
    origin = _github_repository_identity(remote_url)
    if origin != encoder_origin_repository:
        raise SystemExit(
            f"refusing to provision: --encoder-git-root origin {origin!r} does not "
            f"match --encoder-origin-repository {encoder_origin_repository!r}"
        )
    declared_version = _snapshot_declared_version(
        trusted_git, git_dir, home, encoder_commit
    )
    _require_snapshot_version_bump(trusted_git, git_dir, home, encoder_commit)
    if workflow_commit is not None:
        _require_newest_versioned_commit(
            trusted_git, git_dir, home, workflow_commit, encoder_commit
        )
    package = _export_encoder_package(
        trusted_git, git_dir, home, encoder_commit, staging
    )
    _export_reviewed_rulespec_refs(trusted_git, git_dir, home, encoder_commit, staging)
    return declared_version, package


def _signing_trust_roots_payload(
    apply_root: str,
    eval_root: str,
    corpus_release_root: str,
    retired_corpus_release_roots: tuple[str, ...] = (),
    retired_apply_roots: tuple[str, ...] = (),
    retired_apply_inventory: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema": "axiom-encode/signing-trust-roots/v2",
        "apply_ed25519_public_key": apply_root,
        "eval_ed25519_public_key": eval_root,
        "corpus_release_ed25519_public_key": corpus_release_root,
    }
    if retired_corpus_release_roots:
        payload["schema"] = "axiom-encode/signing-trust-roots/v3"
        payload.pop("corpus_release_ed25519_public_key")
        payload["corpus_release_ed25519_public_keys"] = [
            corpus_release_root,
            *retired_corpus_release_roots,
        ]
    if bool(retired_apply_roots) != (retired_apply_inventory is not None):
        raise SystemExit(
            "retired apply roots and the frozen inventory must be supplied together"
        )
    if retired_apply_roots:
        from axiom_encode.retired_apply import validate_retired_apply_inventory

        try:
            inventory = validate_retired_apply_inventory(retired_apply_inventory)
        except ValueError as exc:
            raise SystemExit(f"invalid retired apply frozen inventory: {exc}") from exc
        if any(not root.strip() for root in retired_apply_roots):
            raise SystemExit("retired apply roots must not be empty")
        payload["schema"] = "axiom-encode/signing-trust-roots/v4"
        payload["retired_apply_ed25519_public_keys"] = list(retired_apply_roots)
        payload["retired_apply_inventory"] = inventory
    return payload


def _load_retired_apply_inventory(path: Path) -> dict[str, object]:
    """Read an owner-protected inventory only at supervisor provisioning time."""

    if not path.is_absolute() or Path(os.path.abspath(path)) != path:
        raise SystemExit("retired apply inventory path must be absolute and normalized")
    for component in (path, *path.parents):
        metadata = component.lstat()
        if (
            stat.S_ISLNK(metadata.st_mode)
            or metadata.st_uid != 0
            or metadata.st_mode & 0o022
        ):
            raise SystemExit(
                "retired apply inventory and its parents must be root-owned, non-writable, and free of symlinks"
            )
    if not path.is_file():
        raise SystemExit("retired apply inventory must be a regular file")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise SystemExit("retired apply inventory exceeds 16 MiB")

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    from axiom_encode.retired_apply import validate_retired_apply_inventory

    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
        return validate_retired_apply_inventory(value)
    except (ValueError, UnicodeDecodeError) as exc:
        raise SystemExit(f"invalid retired apply frozen inventory: {exc}") from exc


def _verify_reviewed_pr_selector(
    encoder_package: Path, selector_path: Path, workflow_commit: str
) -> dict:
    """Use only the exported encoder's verifier, never caller approval JSON."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_provisioned_reviewed_pr_admission",
        encoder_package / "reviewed_pr_admission.py",
    )
    if spec is None or spec.loader is None:
        raise SystemExit("reviewed PR verifier is absent from attested encoder")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with selector_path.open("rb") as selector_stream:
        raw_selector = selector_stream.read(4097)
    if len(raw_selector) > 4096:
        raise SystemExit("reviewed PR selector is oversized")
    selector = module.selector_from_payload(json.loads(raw_selector))
    admission = module.verify_reviewed_pr(selector)
    # The admission names the live run's head_sha. That is the attested
    # encoder commit, or the run's workflow commit whose newest versioned
    # commit the encoder commit was proven to be.
    if admission["workflow_commit"] != workflow_commit:
        raise SystemExit("reviewed PR run does not use the attested workflow commit")
    return admission


_MAX_REPLACEMENT_SELECTOR_BYTES = 600 * 1024
# Seconds the isolated run binding may take; its reads retry within this.
_REPLACEMENT_BINDING_TIMEOUT = 900

# Runs in a separate ``-I -B`` interpreter. ``axiom_encode`` is an empty
# package object whose path is the exported tree: the package ``__init__`` is
# not run, and every ``axiom_encode`` import, relative or absolute, resolves
# to the exported files. A module loaded from anywhere else refuses.
_REPLACEMENT_BINDING_CHILD = """
import json, os, sys, types
package_dir, selector_path, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
package = types.ModuleType("axiom_encode")
package.__path__ = [package_dir]
package.__package__ = "axiom_encode"
sys.modules["axiom_encode"] = package
import importlib
with open(selector_path, "rb") as stream:
    raw = stream.read(limit + 1)
if len(raw) > limit:
    sys.exit("reviewed replacement selector is oversized")
try:
    module = importlib.import_module("axiom_encode.reviewed_replacement_run")
    selector, request = module.read_selector_file(json.loads(raw))
    admission = module.verify_replacement_run(selector)
    member = module.attestation_member(admission, request)
except Exception as exc:
    sys.exit(f"reviewed replacement admission refused: {exc}")
root = os.path.realpath(package_dir) + os.sep
for name, loaded in sorted(sys.modules.items()):
    if name.startswith("axiom_encode."):
        origin = getattr(loaded, "__file__", None)
        if origin is None or not os.path.realpath(origin).startswith(root):
            sys.exit(
                f"reviewed replacement binding loaded {name} outside the "
                "attested encoder"
            )
json.dump({"member": member, "admission": admission}, sys.stdout)
"""


def _verify_reviewed_replacement_selector(
    encoder_package: Path, selector_path: Path, workflow_commit: str
) -> tuple[dict, dict]:
    """The replacement members of the attestation, read live by exported code.

    Only the run-scoped selector file crosses from the caller (the selector
    and the dispatch request). The exported encoder's run binding, run in a
    separate isolated interpreter that imports only the exported tree, reads
    the signing run, the reviews and the candidate from GitHub, and builds
    the writer's six members; switched off, it refuses before any read.
    """
    if not (encoder_package / "reviewed_replacement_run.py").is_file():
        raise SystemExit(
            "reviewed replacement run binding is absent from attested encoder"
        )
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _REPLACEMENT_BINDING_CHILD,
            str(encoder_package),
            str(selector_path),
            str(_MAX_REPLACEMENT_SELECTOR_BYTES),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=_REPLACEMENT_BINDING_TIMEOUT,
    )
    if completed.returncode != 0:
        lines = [line for line in completed.stderr.splitlines() if line.strip()]
        raise SystemExit(
            lines[-1] if lines else "reviewed replacement admission refused"
        )
    try:
        result = json.loads(completed.stdout)
        member, admission = result["member"], result["admission"]
    except (ValueError, KeyError, TypeError) as exc:
        raise SystemExit("reviewed replacement binding gave no admission") from exc
    if not isinstance(admission, dict) or not isinstance(member, dict):
        raise SystemExit("reviewed replacement binding gave no admission")
    if admission.get("workflow_commit") != workflow_commit:
        raise SystemExit(
            "reviewed replacement run does not use the attested workflow commit"
        )
    return member, admission


def provision(
    destination: Path,
    supervisor: Path,
    site_packages: Path,
    apply_root: str,
    eval_root: str,
    corpus_release_root: str,
    git: Path,
    require_prefix_under: Path | None = None,
    patchelf: str | None = None,
    max_runtime_files: int = DEFAULT_MAX_RUNTIME_FILES,
    encoder_origin_repository: str | None = None,
    encoder_commit: str | None = None,
    encoder_git_root: Path | None = None,
    codex_cli_archive: Path | None = None,
    install_pinned_codex_cli: bool = False,
    retired_corpus_release_roots: tuple[str, ...] = (),
    retired_apply_roots: tuple[str, ...] = (),
    retired_apply_inventory_path: Path | None = None,
    reviewed_pr_selector: Path | None = None,
    workflow_commit: str | None = None,
    program_rules_engine_binary: Path | None = None,
    program_rules_engine_commit: str | None = None,
    reviewed_replacement_selector: Path | None = None,
) -> None:
    if reviewed_replacement_selector is not None:
        # A replacement is one promotion: never together with a new-module
        # admission, and never without the attested encoder and the program
        # engine that whole-tree validation compiles the programs with.
        if reviewed_pr_selector is not None:
            raise SystemExit(
                "refusing to provision: a reviewed replacement and a reviewed PR "
                "admission cannot share one runtime"
            )
        if program_rules_engine_binary is None:
            raise SystemExit(
                "refusing to provision: a reviewed replacement requires the "
                "program engine"
            )
    if (program_rules_engine_binary is None) != (program_rules_engine_commit is None):
        raise SystemExit(
            "refusing to provision: --program-rules-engine-binary and "
            "--program-rules-engine-commit must be supplied together or not at all"
        )
    if any(not root.strip() for root in retired_corpus_release_roots):
        raise SystemExit(
            "refusing to provision: retired corpus release roots must not be empty"
        )
    retired_inventory = (
        _load_retired_apply_inventory(retired_apply_inventory_path)
        if retired_apply_inventory_path is not None
        else None
    )
    trust_payload = _signing_trust_roots_payload(
        apply_root,
        eval_root,
        corpus_release_root,
        retired_corpus_release_roots,
        retired_apply_roots,
        retired_inventory,
    )
    encoder_attestation_args = (
        encoder_origin_repository,
        encoder_commit,
        encoder_git_root,
    )
    provision_encoder = all(arg is not None for arg in encoder_attestation_args)
    if reviewed_pr_selector is not None and not provision_encoder:
        raise SystemExit("reviewed PR admission requires an attested encoder snapshot")
    if reviewed_replacement_selector is not None and not provision_encoder:
        raise SystemExit(
            "reviewed replacement admission requires an attested encoder snapshot"
        )
    if workflow_commit is not None and not provision_encoder:
        raise SystemExit(
            "refusing to provision: --workflow-commit requires an attested encoder "
            "snapshot"
        )
    if program_rules_engine_binary is not None and not provision_encoder:
        raise SystemExit(
            "refusing to provision: a program engine is recorded only in the "
            "runtime attestation, which requires an attested encoder snapshot"
        )
    # Every new input is verified before anything is staged, so a refused
    # engine leaves no partial destination behind.
    verified_program_engine = (
        _verify_program_rules_engine(
            program_rules_engine_binary, str(program_rules_engine_commit)
        )
        if program_rules_engine_binary is not None
        else None
    )
    if (
        any(arg is not None for arg in encoder_attestation_args)
        and not provision_encoder
    ):
        raise SystemExit(
            "refusing to provision: --encoder-origin-repository, --encoder-commit, "
            "and --encoder-git-root must be supplied together or not at all"
        )
    trusted_git = _resolve_trusted_git(git)
    source_runtime = Path(sys.base_prefix).resolve(strict=True)
    source_interpreter = Path(sys.executable).resolve(strict=True)
    _assert_sane_source_prefix(source_runtime, require_prefix_under, max_runtime_files)

    # Verify + export the encoder from the attested commit BEFORE staging, into a
    # root-owned scratch tree that is discarded at the end. The overlaid bytes —
    # not an arbitrary caller --site-packages axiom_encode — are what execute and
    # what the attestation names, so the runtime provably IS the attested commit.
    encoder_staging: Path | None = None
    declared_version: str | None = None
    encoder_package: Path | None = None
    if provision_encoder:
        assert encoder_git_root is not None  # narrowed by provision_encoder
        assert encoder_commit is not None
        assert encoder_origin_repository is not None
        encoder_staging = Path(tempfile.mkdtemp(prefix="axiom-encoder-snapshot-"))
        declared_version, encoder_package = _verify_and_export_encoder_snapshot(
            trusted_git,
            encoder_git_root,
            encoder_commit,
            encoder_origin_repository,
            encoder_staging,
            workflow_commit=workflow_commit,
        )
    try:
        reviewed_pr_admission = None
        if reviewed_pr_selector is not None:
            # Only selectors cross from the caller; authority is freshly read by
            # code exported from the verified encoder commit, under root custody.
            assert encoder_package is not None
            assert encoder_commit is not None
            reviewed_pr_admission = _verify_reviewed_pr_selector(
                encoder_package,
                reviewed_pr_selector,
                workflow_commit if workflow_commit is not None else encoder_commit,
            )
        reviewed_replacement = None
        if reviewed_replacement_selector is not None:
            assert encoder_package is not None
            assert encoder_commit is not None
            reviewed_replacement = _verify_reviewed_replacement_selector(
                encoder_package,
                reviewed_replacement_selector,
                workflow_commit if workflow_commit is not None else encoder_commit,
            )
        runtime = destination / "python"
        _stage_runtime_tree(source_runtime, runtime, site_packages)
        interpreter = runtime / source_interpreter.relative_to(source_runtime)
        _purge_interpreter_directory(runtime, interpreter)
        # copytree created a fresh prefix. A previously provisioned source can
        # carry a broker with its old interpreter path, an old attestation and
        # the old encoder's reviewed RuleSpec records; none of them belongs to
        # this installation. Remove only those copied entries before probing
        # the new runtime, then publish fresh ones exclusively.
        for inherited in (
            interpreter.parent / "git",
            runtime / _RUNTIME_ATTESTATION_FILENAME,
        ):
            inherited.unlink(missing_ok=True)
        inherited_refs = runtime / _REVIEWED_RULESPEC_REFS_EXPORT
        if inherited_refs.is_dir() and not inherited_refs.is_symlink():
            shutil.rmtree(inherited_refs)
        else:
            inherited_refs.unlink(missing_ok=True)
        package_tree_sha256: str | None = None
        if provision_encoder:
            assert encoder_package is not None
            installed_package = _overlay_encoder_package(runtime, encoder_package)
            # Hash the INSTALLED package (exactly what the CLI hashes at apply
            # time via Path(__file__).parent) so the recorded tree digest binds
            # the executing bytes.
            package_tree_sha256 = _deterministic_package_tree_sha256(installed_package)
            # Inside the runtime prefix, so the supervisor's trusted-tree checks
            # (root-owned, no symlinks or special files) cover the records, and
            # the CLI locates them from its own prefix rather than an argument.
            assert encoder_staging is not None
            shutil.copytree(
                encoder_staging / _REVIEWED_RULESPEC_REFS_EXPORT,
                runtime / _REVIEWED_RULESPEC_REFS_EXPORT,
                symlinks=True,
            )
        if sys.platform == "linux":
            if not patchelf:
                patchelf = shutil.which("patchelf")
                if patchelf is None:
                    raise SystemExit(
                        "patchelf is required on linux to relocate the runtime "
                        "(install it or pass --patchelf)"
                    )
            _relocate_elf_rpaths(runtime, patchelf)
        _assert_self_contained(runtime, source_runtime, interpreter)
        _install_trusted_git_wrapper(interpreter.parent, interpreter, trusted_git)
        codex_cli = (
            _install_pinned_codex_cli(destination, codex_cli_archive)
            if install_pinned_codex_cli
            else None
        )
        launcher = destination / "axiom-encode"
        launcher.write_text(
            f"#!{interpreter} -I\nraise SystemExit('launcher executed')\n"
        )
        launcher.chmod(0o755)
        program_rules_engine = None
        if program_rules_engine_binary is not None:
            assert program_rules_engine_commit is not None
            assert verified_program_engine is not None
            program_rules_engine = _install_program_rules_engine(
                runtime,
                *verified_program_engine,
                str(program_rules_engine_commit),
            )
        trust = destination / "signing-trust-roots.json"
        trust.write_text(json.dumps(trust_payload, sort_keys=True) + "\n")
        trust.chmod(0o644)
        if provision_encoder:
            assert encoder_origin_repository is not None
            assert encoder_commit is not None
            assert declared_version is not None
            assert package_tree_sha256 is not None
            _publish_runtime_attestation(
                runtime,
                encoder_origin_repository,
                encoder_commit,
                declared_version,
                package_tree_sha256,
                codex_cli,
                reviewed_pr_admission,
                workflow_commit,
                program_rules_engine,
                reviewed_replacement,
            )
        shutil.copy2(supervisor, destination / "axiom-encode-signing-supervisor")
        (destination / "axiom-encode-signing-supervisor").chmod(0o755)
    finally:
        if encoder_staging is not None:
            shutil.rmtree(encoder_staging, ignore_errors=True)


def _argument_parser() -> argparse.ArgumentParser:
    """What ``__main__`` parses. tests/test_verification_site_packages_lock.py
    reads workflow calls with it, so it checks the values this script acts on."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--supervisor", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--apply-root", required=True)
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--corpus-release-root", required=True)
    parser.add_argument(
        "--retired-corpus-release-root",
        action="append",
        default=[],
        help="Retired verification-only corpus release root; repeat for each key.",
    )
    parser.add_argument(
        "--retired-apply-root",
        action="append",
        default=[],
        help="Retired verification-only apply root (raw base64); requires frozen inventory.",
    )
    parser.add_argument(
        "--retired-apply-inventory",
        type=Path,
        default=None,
        help="Owner-reviewed root-protected frozen inventory; copied inline into protected trust.",
    )
    parser.add_argument(
        "--install-pinned-codex-cli",
        action="store_true",
        help="Fetch/install the repository-pinned Codex CLI for subscription generation.",
    )
    parser.add_argument(
        "--git",
        type=Path,
        required=True,
        help="Exact root-owned Git executable exposed inside the isolated PATH.",
    )
    parser.add_argument(
        "--require-prefix-under",
        type=Path,
        default=None,
        help="Refuse unless the invoking interpreter's prefix is under this "
        "directory (CI passes the tool-cache root).",
    )
    parser.add_argument(
        "--patchelf",
        default=None,
        help="patchelf binary for the linux RPATH relocation pass.",
    )
    parser.add_argument(
        "--max-runtime-files",
        type=int,
        default=DEFAULT_MAX_RUNTIME_FILES,
        help="Refuse prefixes holding more files than this (copy-equivalent "
        "count, following symlinks the way the copy will).",
    )
    parser.add_argument(
        "--codex-cli-archive",
        type=Path,
        default=None,
        help="Optional pre-fetched exact pinned npm archive.",
    )
    parser.add_argument(
        "--encoder-origin-repository",
        default=None,
        help="Canonical github.com/OWNER/REPO identity the encoder git dir's "
        "origin must normalize to. Recorded in runtime-attestation.json. Requires "
        "--encoder-commit and --encoder-git-root.",
    )
    parser.add_argument(
        "--encoder-commit",
        default=None,
        help="Full 40-hex commit to attest. The runtime's axiom_encode package is "
        "built from a git archive of THIS commit (not from --site-packages), and "
        "--encoder-git-root HEAD must equal it.",
    )
    parser.add_argument(
        "--encoder-git-root",
        type=Path,
        default=None,
        help="Encoder checkout whose .git is copied root-owned and verified "
        "(commit present, HEAD==commit, origin, declared version, version-bump "
        "invariant) before its src/axiom_encode is archived into the runtime. Must "
        "have full history (fetch-depth: 0) for the version-bump check.",
    )
    parser.add_argument(
        "--reviewed-pr-selector",
        type=Path,
        help="Run-scoped selector only; attested verifier must fetch live GitHub approval before admission.",
    )
    parser.add_argument(
        "--workflow-commit",
        default=None,
        help="The run's GITHUB_SHA. --encoder-commit must be the newest commit "
        "on its first-parent history that passes the version-bump rule and "
        "carries the same signing workflow. Recorded in runtime-attestation.json. "
        "Requires --encoder-commit.",
    )
    parser.add_argument(
        "--program-rules-engine-binary",
        type=Path,
        default=None,
        help="Engine binary built and bound (engine-bind receipt beside it) at "
        "the RuleSpec pin axiom_artifact_rules_engine_ref, which compiles the "
        "published programs. Copied root-owned under the destination and "
        "recorded in runtime-attestation.json. Requires "
        "--program-rules-engine-commit and an attested encoder.",
    )
    parser.add_argument(
        "--program-rules-engine-commit",
        default=None,
        help="Full 40-hex commit of --program-rules-engine-binary.",
    )
    parser.add_argument(
        "--reviewed-replacement-selector",
        type=Path,
        default=None,
        help="Run-scoped reviewed replacement selector file (inactive lane). "
        "The attested encoder's run binding reads the live run, reviews and "
        "candidate before admission. Requires an attested encoder and the "
        "program engine; not with --reviewed-pr-selector.",
    )
    return parser


if __name__ == "__main__":
    args = _argument_parser().parse_args()
    provision(
        args.destination.resolve(),
        args.supervisor.resolve(),
        args.site_packages.resolve(),
        args.apply_root,
        args.eval_root,
        args.corpus_release_root,
        args.git,
        args.require_prefix_under,
        args.patchelf,
        args.max_runtime_files,
        args.encoder_origin_repository,
        args.encoder_commit,
        args.encoder_git_root.resolve() if args.encoder_git_root is not None else None,
        args.codex_cli_archive.resolve()
        if args.codex_cli_archive is not None
        else None,
        args.install_pinned_codex_cli,
        tuple(args.retired_corpus_release_root),
        tuple(args.retired_apply_root),
        args.retired_apply_inventory,
        args.reviewed_pr_selector,
        args.workflow_commit,
        # Not resolved: a symlink must reach the no-follow open and refuse.
        args.program_rules_engine_binary.absolute()
        if args.program_rules_engine_binary is not None
        else None,
        args.program_rules_engine_commit,
        reviewed_replacement_selector=args.reviewed_replacement_selector,
    )
