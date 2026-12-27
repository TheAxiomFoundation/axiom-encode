"""Canonical country-checkout routing for RuleSpec content.

RuleSpec content has one supported on-disk shape::

    rulespec-<country>/<jurisdiction>/...

For example, ``us-ca:regulations/mpp/63-300/1`` resolves beneath
``rulespec-us/us-ca``.  A flat ``rulespec-us-ca`` checkout, a workspace that
merely contains a matching checkout, or a checkout alias inferred from Git
origin is not a RuleSpec content root.  Callers must authorize the exact
country checkout (for dependencies) or its direct jurisdiction child (for the
active content root).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import subprocess
import sys
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, NamedTuple

from .constants import RULESPEC_COMPOSITION_SPEC_ROOT, RULESPEC_FILESYSTEM_ROOTS


class _GitProbeError(RuntimeError):
    """Git identity could not be checked for an observed repository boundary."""

    def __init__(self, message: str, *, category: str = "error") -> None:
        super().__init__(message)
        self.category = category


class CanonicalRuleSpecCheckoutInspection(NamedTuple):
    """Canonical checkout identity and a stable rejection code."""

    name: str | None
    rejection: str | None


class _PathMutationStamp(NamedTuple):
    """Cheap identity and metadata stamp for one filesystem entry."""

    device: int
    inode: int
    mode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    content_sha256: str | None


@dataclass(frozen=True)
class _CheckoutMutationFingerprint:
    """Filesystem and environment inputs that determine checkout admission."""

    path_identities: tuple[tuple[Path, tuple[int, int, int]], ...]
    directory_stamps: tuple[tuple[Path, _PathMutationStamp], ...]
    git_path_identities: tuple[
        tuple[Path, tuple[tuple[Path, tuple[int, int, int]], ...] | None], ...
    ]
    git_input_stamps: tuple[tuple[Path, _PathMutationStamp | None], ...]
    git_environment: tuple[tuple[str, str | None], ...]


@dataclass(frozen=True)
class _CachedCheckoutInspection:
    inspection: CanonicalRuleSpecCheckoutInspection
    git_config_inputs: tuple[Path, ...]
    fingerprint: _CheckoutMutationFingerprint


@dataclass(frozen=True)
class _CheckoutAdmissionSnapshot:
    """Pre-inspection inputs used to admit one stable cache entry."""

    git_config_inputs: tuple[Path, ...]
    fingerprint: _CheckoutMutationFingerprint


@dataclass
class _RuleSpecRoutingCache:
    """Successful checkout identity probes admitted for one bounded operation."""

    checkout_inspections: dict[tuple[Path, bool, bool], _CachedCheckoutInspection] = (
        field(default_factory=dict)
    )


_RULESPEC_ROUTING_CACHE: ContextVar[_RuleSpecRoutingCache | None] = ContextVar(
    "axiom_rulespec_routing_cache",
    default=None,
)


@contextmanager
def _rulespec_routing_cache_scope() -> Iterator[_RuleSpecRoutingCache]:
    """Reuse successful identity probes only for one explicit operation.

    ``_has_only_plain_git_inputs`` decides which of them may be kept.
    """

    current = _RULESPEC_ROUTING_CACHE.get()
    if current is not None:
        yield current
        return
    cache = _RuleSpecRoutingCache()
    token = _RULESPEC_ROUTING_CACHE.set(cache)
    try:
        yield cache
    finally:
        _RULESPEC_ROUTING_CACHE.reset(token)


_CHECKOUT_IDENTITY_MEMO: ContextVar[
    dict[tuple[Path, bool, bool], _CachedCheckoutInspection] | None
] = ContextVar("axiom_checkout_identity_memo", default=None)


@contextmanager
def _checkout_identity_memo_scope() -> Iterator[None]:
    """Reuse one successful checkout inspection for the rest of one scan.

    A repository-wide scan asks for the identity of the same checkout once per
    module. Inside this scope a successful inspection is kept and served again
    only while its mutation fingerprint (path identities, the checkout
    directory stamp, the hashed Git marker, HEAD and config files, the Git
    environment) is unchanged. A rejection is never kept. Unlike the routing
    cache, this also admits the trusted supervisor's fixed Git environment
    (``GIT_CONFIG_GLOBAL=/dev/null``, ``GIT_CONFIG_NOSYSTEM=1``), where the
    only configuration files are the repository's own, and only when those
    contain no include directive. ``_has_only_plain_git_inputs`` decides
    which inspections may be kept.
    """

    if _CHECKOUT_IDENTITY_MEMO.get() is not None:
        yield
        return
    token = _CHECKOUT_IDENTITY_MEMO.set({})
    try:
        yield
    finally:
        _CHECKOUT_IDENTITY_MEMO.reset(token)


def _path_mutation_stamp(
    path: Path,
    *,
    hash_regular_file: bool = False,
) -> _PathMutationStamp | None:
    """Return a stable lstat stamp, optionally binding regular-file contents."""

    # A caller's ``Path`` is used as is: ``Path(path)`` builds a copy that
    # has to parse its string form again on every lstat, and the RuleSpec
    # symlink audits stamp the same directories millions of times in one
    # validation run. The lstat target and the result are the same.
    if not isinstance(path, Path):
        path = Path(path)
    try:
        before = path.lstat()
    except OSError:
        return None
    digest = None
    if hash_regular_file and stat.S_ISREG(before.st_mode):
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            after = path.lstat()
        except OSError:
            return None
        if _stat_identity(after) != _stat_identity(before):
            return None
    return _PathMutationStamp(
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
        digest,
    )


def _stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    """Return fields that must remain stable while a file is fingerprinted."""

    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _path_identity_fingerprint(
    path: Path,
) -> tuple[tuple[Path, tuple[int, int, int]], ...] | None:
    """Bind every lexical component to its inode and file type."""

    absolute = Path(os.path.abspath(Path(path).expanduser()))
    components: list[tuple[Path, tuple[int, int, int]]] = []
    cursor = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        cursor /= part
        stamp = _path_mutation_stamp(cursor)
        if stamp is None:
            return None
        components.append((cursor, (stamp.device, stamp.inode, stamp.mode)))
    return tuple(components)


def jurisdiction_country(prefix: str) -> str:
    """Return the country portion of a jurisdiction repo prefix (us-ca -> us)."""
    return prefix.split("-", 1)[0]


def monorepo_checkout_name(prefix: str) -> str:
    """Return the country monorepo repository name for a jurisdiction prefix."""
    return f"rulespec-{jurisdiction_country(prefix)}"


def _lexical_rulespec_path(path: Path) -> Path | None:
    """Return one absolute path only when no component is caller-controlled indirection."""

    raw = Path(os.path.abspath(Path(path).expanduser()))
    if sys.platform == "darwin":
        for alias, expected_target in (
            (Path("/var"), Path("/private/var")),
            (Path("/tmp"), Path("/private/tmp")),
            (Path("/etc"), Path("/private/etc")),
        ):
            try:
                relative = raw.relative_to(alias)
            except ValueError:
                continue
            try:
                if alias.is_symlink() and alias.resolve(strict=True) == expected_target:
                    raw = expected_target / relative
            except OSError:
                pass
            break

    cursor = Path(raw.anchor)
    for part in raw.parts[1:]:
        cursor /= part
        if cursor.is_symlink():
            return None
    return raw


def _canonical_country_checkout_name(
    path: Path,
    *,
    allow_composition_specs: bool = False,
    allow_checkout_source_roots: bool = False,
) -> str | None:
    """Return the exact canonical country-checkout name for ``path``."""

    return inspect_canonical_rulespec_checkout(
        path,
        allow_composition_specs=allow_composition_specs,
        allow_checkout_source_roots=allow_checkout_source_roots,
    ).name


def inspect_canonical_rulespec_checkout(
    path: Path,
    *,
    allow_composition_specs: bool = False,
    allow_checkout_source_roots: bool = False,
) -> CanonicalRuleSpecCheckoutInspection:
    """Inspect one exact country checkout without weakening route acceptance."""

    memo = _CHECKOUT_IDENTITY_MEMO.get()
    if memo is None:
        return _inspect_canonical_rulespec_checkout_routed(
            path,
            allow_composition_specs=allow_composition_specs,
            allow_checkout_source_roots=allow_checkout_source_roots,
        )
    memo_key = (
        Path(os.path.abspath(Path(path).expanduser())),
        allow_composition_specs,
        allow_checkout_source_roots,
    )
    memoized = memo.get(memo_key)
    if memoized is not None:
        current_fingerprint = _checkout_mutation_fingerprint(
            memo_key[0],
            git_config_inputs=memoized.git_config_inputs,
        )
        if current_fingerprint == memoized.fingerprint:
            return memoized.inspection
        memo.pop(memo_key, None)

    before_inputs = _memo_git_config_inputs(memo_key[0])
    before = (
        _checkout_mutation_fingerprint(
            memo_key[0],
            git_config_inputs=before_inputs,
        )
        if before_inputs is not None
        else None
    )
    inspection = _inspect_canonical_rulespec_checkout_routed(
        path,
        allow_composition_specs=allow_composition_specs,
        allow_checkout_source_roots=allow_checkout_source_roots,
    )
    if inspection.name is None or before is None:
        return inspection
    after_inputs = _memo_git_config_inputs(memo_key[0])
    if after_inputs != before_inputs or after_inputs is None:
        return inspection
    after = _checkout_mutation_fingerprint(
        memo_key[0],
        git_config_inputs=after_inputs,
    )
    if after is not None and after == before and _has_only_plain_git_inputs(after):
        memo[memo_key] = _CachedCheckoutInspection(
            inspection=inspection,
            git_config_inputs=after_inputs,
            fingerprint=after,
        )
    return inspection


def _memo_git_config_inputs(checkout: Path) -> tuple[Path, ...] | None:
    """Return the Git config files an identity probe reads, or ``None``.

    ``None`` means the inputs are not known exactly, and the inspection is not
    memoized.
    """

    try:
        git_boundary = _nearest_git_boundary(checkout)
    except _GitProbeError:
        return None
    if git_boundary is None:
        return ()
    try:
        return _git_config_input_paths(str(checkout))
    except UnicodeError:
        return None
    except _GitProbeError as exc:
        if exc.category != "custom-config-environment":
            return None
    if not _is_repository_only_git_config_environment():
        return None
    git_directory = _git_directory_from_marker(git_boundary / ".git")
    if git_directory is None:
        return None
    common_directory = _git_common_directory(git_directory)
    if common_directory is None:
        return None
    for config_file in (
        git_directory / "config",
        git_directory / "config.worktree",
        common_directory / "config",
        common_directory / "config.worktree",
    ):
        try:
            if not config_file.exists() and not config_file.is_symlink():
                continue
            if config_file.is_symlink() or not config_file.is_file():
                return None
            if "include" in config_file.read_text(encoding="utf-8").casefold():
                return None
        except (OSError, UnicodeError):
            return None
    return ()


def _is_repository_only_git_config_environment() -> bool:
    """Return whether Git reads no global or system configuration file.

    This is the trusted supervisor's fixed child environment.
    """

    return (
        os.environ.get("GIT_CONFIG_GLOBAL") == "/dev/null"
        and os.environ.get("GIT_CONFIG_SYSTEM", "/dev/null") == "/dev/null"
        and os.environ.get("GIT_CONFIG_NOSYSTEM") == "1"
    )


def _inspect_canonical_rulespec_checkout_routed(
    path: Path,
    *,
    allow_composition_specs: bool = False,
    allow_checkout_source_roots: bool = False,
) -> CanonicalRuleSpecCheckoutInspection:
    """Inspect one checkout through the operation routing cache, if any."""

    cache = _RULESPEC_ROUTING_CACHE.get()
    cache_key = (
        Path(os.path.abspath(Path(path).expanduser())),
        allow_composition_specs,
        allow_checkout_source_roots,
    )
    cached = cache.checkout_inspections.get(cache_key) if cache is not None else None
    if cached is not None:
        current_fingerprint = _checkout_mutation_fingerprint(
            cache_key[0],
            git_config_inputs=cached.git_config_inputs,
        )
        if current_fingerprint == cached.fingerprint:
            return cached.inspection
        cache.checkout_inspections.pop(cache_key, None)

    if cache is None:
        return _inspect_canonical_rulespec_checkout_uncached(
            path,
            allow_composition_specs=allow_composition_specs,
            allow_checkout_source_roots=allow_checkout_source_roots,
        )

    for _attempt in range(2):
        before = _checkout_admission_snapshot(cache_key[0])
        inspection = _inspect_canonical_rulespec_checkout_uncached(
            path,
            allow_composition_specs=allow_composition_specs,
            allow_checkout_source_roots=allow_checkout_source_roots,
        )
        if inspection.name is None or before is None:
            return inspection
        cached_inspection = _cacheable_checkout_inspection(
            cache_key[0],
            inspection,
            before=before,
        )
        if cached_inspection is not None:
            if _has_only_plain_git_inputs(cached_inspection.fingerprint):
                cache.checkout_inspections[cache_key] = cached_inspection
            return inspection

    return CanonicalRuleSpecCheckoutInspection(
        None, "checkout-mutated-during-inspection"
    )


def _checkout_admission_snapshot(
    checkout: Path,
) -> _CheckoutAdmissionSnapshot | None:
    """Capture admission inputs before a successful identity inspection."""

    try:
        git_boundary = _nearest_git_boundary(checkout)
        git_config_inputs = (
            _git_config_input_paths(str(checkout)) if git_boundary is not None else ()
        )
    except (_GitProbeError, UnicodeError):
        return None
    fingerprint = _checkout_mutation_fingerprint(
        checkout,
        git_config_inputs=git_config_inputs,
    )
    if fingerprint is None:
        return None
    return _CheckoutAdmissionSnapshot(
        git_config_inputs=git_config_inputs,
        fingerprint=fingerprint,
    )


def _cacheable_checkout_inspection(
    checkout: Path,
    inspection: CanonicalRuleSpecCheckoutInspection,
    *,
    before: _CheckoutAdmissionSnapshot,
) -> _CachedCheckoutInspection | None:
    """Cache a successful admission only when its input snapshot stayed stable."""

    try:
        git_boundary = _nearest_git_boundary(checkout)
        git_config_inputs = (
            _git_config_input_paths(str(checkout)) if git_boundary is not None else ()
        )
    except (_GitProbeError, UnicodeError):
        return None
    if git_config_inputs != before.git_config_inputs:
        return None
    after = _checkout_mutation_fingerprint(
        checkout,
        git_config_inputs=git_config_inputs,
    )
    if after is None or after != before.fingerprint:
        return None
    return _CachedCheckoutInspection(
        inspection=inspection,
        git_config_inputs=git_config_inputs,
        fingerprint=after,
    )


def _checkout_mutation_fingerprint(
    checkout: Path,
    *,
    git_config_inputs: tuple[Path, ...],
) -> _CheckoutMutationFingerprint | None:
    """Fingerprint checkout admission inputs without invoking Git or walking files."""

    lexical = _lexical_rulespec_path(checkout)
    if lexical is None:
        return None
    path_identities = _path_identity_fingerprint(lexical)
    if path_identities is None:
        return None

    try:
        git_boundary = _nearest_git_boundary(lexical)
    except _GitProbeError:
        return None
    directory_stamps: list[tuple[Path, _PathMutationStamp]] = []
    for directory in (lexical,):
        stamp = _path_mutation_stamp(directory)
        if stamp is None or not stat.S_ISDIR(stamp.mode):
            return None
        directory_stamps.append((directory, stamp))
    git_paths = _git_identity_input_paths(
        lexical,
        git_boundary=git_boundary,
        git_config_inputs=git_config_inputs,
    )
    git_path_identities = tuple(
        (path, _path_identity_fingerprint(path)) for path in git_paths
    )
    git_input_stamps = tuple(
        (path, _path_mutation_stamp(path, hash_regular_file=True)) for path in git_paths
    )
    git_environment = tuple(
        (name, os.environ.get(name))
        for name in sorted(
            {
                "HOME",
                "XDG_CONFIG_HOME",
                *(name for name in os.environ if name.startswith("GIT_")),
            }
        )
    )
    return _CheckoutMutationFingerprint(
        path_identities=path_identities,
        directory_stamps=tuple(directory_stamps),
        git_path_identities=git_path_identities,
        git_input_stamps=git_input_stamps,
        git_environment=git_environment,
    )


# The variable `worktree` where Git reads a name: at the start of a line or
# after a section header. `extensions.worktreeConfig` is another variable.
_GIT_WORKTREE_SETTING = re.compile(
    rb"(?im)(?:^|\])[ \t\r\f\v]*worktree[ \t\r\f\v]*(?:=|$)"
)
# Variables that point Git at a place or at settings outside the fingerprint.
_GIT_LOCATION_VARIABLES = (
    "GIT_DIR",
    "GIT_COMMON_DIR",
    "GIT_WORK_TREE",
    "GIT_CONFIG",
    "GIT_CONFIG_PARAMETERS",
)


def _has_only_plain_git_inputs(fingerprint: _CheckoutMutationFingerprint) -> bool:
    """Return whether an inspection with this fingerprint may be kept.

    The fingerprint stamps a link by itself, not by the file behind it, and it
    doesn't hold what a worktree setting, one of ``_GIT_LOCATION_VARIABLES`` or
    an include among the ``GIT_CONFIG_KEY_*`` names. In a reftable repository
    ``HEAD`` is a stub that doesn't name the branch.
    """

    if any(name in os.environ for name in _GIT_LOCATION_VARIABLES) or any(
        name.startswith("GIT_CONFIG_KEY_") and value.casefold().startswith("include")
        for name, value in os.environ.items()
    ):
        return False
    for path, stamp in fingerprint.git_input_stamps:
        if stamp is None or stat.S_ISDIR(stamp.mode):
            continue
        if not stat.S_ISREG(stamp.mode):
            return False
        try:
            content = path.read_bytes()
        except OSError:
            return False
        if _GIT_WORKTREE_SETTING.search(content):
            return False
        if path.name == "HEAD" and content.startswith(b"ref: refs/heads/.invalid"):
            return False
    return True


def _git_identity_input_paths(
    checkout: Path,
    *,
    git_boundary: Path | None,
    git_config_inputs: tuple[Path, ...],
) -> tuple[Path, ...]:
    """Return files whose mutation can change Git worktree/origin identity."""

    candidate_markers = {
        directory / ".git" for directory in (checkout, *checkout.parents)
    }
    if git_boundary is None:
        return tuple(sorted(candidate_markers, key=str))
    marker = git_boundary / ".git"
    paths = {marker, *git_config_inputs}
    paths.update(candidate_markers)
    git_directory = _git_directory_from_marker(marker)
    if git_directory is not None:
        paths.update(
            {
                git_directory,
                git_directory / "commondir",
                git_directory / "config",
                git_directory / "config.worktree",
                git_directory / "HEAD",
            }
        )
        common_directory = _git_common_directory(git_directory)
        if common_directory is not None:
            paths.update(
                {
                    common_directory,
                    common_directory / "config",
                    common_directory / "config.worktree",
                    # Git also reads ``origin`` from these legacy remote
                    # files when the configuration does not define it.
                    common_directory / "remotes",
                    common_directory / "remotes" / "origin",
                    common_directory / "branches",
                    common_directory / "branches" / "origin",
                }
            )
    home = Path(os.environ.get("HOME", str(Path.home()))).expanduser()
    xdg_config_home = Path(
        os.environ.get("XDG_CONFIG_HOME") or str(home / ".config")
    ).expanduser()
    paths.update({home / ".gitconfig", xdg_config_home / "git/config"})
    return tuple(sorted((Path(path) for path in paths), key=str))


def _git_directory_from_marker(marker: Path) -> Path | None:
    """Resolve a directory marker or linked-worktree gitdir file lexically."""

    if marker.is_dir():
        return marker
    if not marker.is_file() or marker.is_symlink():
        return None
    try:
        marker_text = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    prefix = "gitdir:"
    if not marker_text.lower().startswith(prefix):
        return None
    raw_git_directory = Path(marker_text[len(prefix) :].strip()).expanduser()
    if not raw_git_directory.is_absolute():
        raw_git_directory = marker.parent / raw_git_directory
    return Path(os.path.abspath(raw_git_directory))


def _git_common_directory(git_directory: Path) -> Path | None:
    """Resolve the common Git directory used by linked worktrees."""

    marker = git_directory / "commondir"
    if not marker.is_file() or marker.is_symlink():
        return git_directory
    try:
        raw_common_directory = Path(marker.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeError):
        return None
    if not raw_common_directory.is_absolute():
        raw_common_directory = git_directory / raw_common_directory
    return Path(os.path.abspath(raw_common_directory))


def _inspect_canonical_rulespec_checkout_uncached(
    path: Path,
    *,
    allow_composition_specs: bool = False,
    allow_checkout_source_roots: bool = False,
) -> CanonicalRuleSpecCheckoutInspection:
    """Inspect one checkout before it is admitted to an operation cache."""

    lexical = _lexical_rulespec_path(path)
    if lexical is None:
        return CanonicalRuleSpecCheckoutInspection(None, "lexical-path-rejected")
    if not lexical.is_dir():
        return CanonicalRuleSpecCheckoutInspection(None, "checkout-not-directory")
    checkout = lexical.resolve()
    name = checkout.name
    if not name.startswith("rulespec-"):
        return CanonicalRuleSpecCheckoutInspection(None, "checkout-name-prefix")
    country = name.removeprefix("rulespec-")
    if re.fullmatch(r"[a-z]{2}", country) is None:
        return CanonicalRuleSpecCheckoutInspection(None, "checkout-country-name")
    blocked_roots = RULESPEC_FILESYSTEM_ROOTS
    if allow_checkout_source_roots:
        for root_name in RULESPEC_FILESYSTEM_ROOTS:
            source_root = checkout / root_name
            if (source_root.exists() or source_root.is_symlink()) and (
                source_root.is_symlink() or not source_root.is_dir()
            ):
                return CanonicalRuleSpecCheckoutInspection(
                    None, "checkout-source-root-not-directory"
                )
        blocked_roots = frozenset()
    elif allow_composition_specs:
        composition_root = checkout / RULESPEC_COMPOSITION_SPEC_ROOT
        if (composition_root.exists() or composition_root.is_symlink()) and (
            composition_root.is_symlink() or not composition_root.is_dir()
        ):
            return CanonicalRuleSpecCheckoutInspection(
                None, "composition-root-not-directory"
            )
        blocked_roots = blocked_roots - {RULESPEC_COMPOSITION_SPEC_ROOT}
    if any(
        (checkout / root_name).exists() or (checkout / root_name).is_symlink()
        for root_name in blocked_roots
    ):
        return CanonicalRuleSpecCheckoutInspection(None, "atomic-root-at-checkout")
    try:
        git_boundary = _nearest_git_boundary(checkout)
    except _GitProbeError as exc:
        return CanonicalRuleSpecCheckoutInspection(
            None, f"git-boundary-probe-{exc.category}"
        )
    if git_boundary is not None and git_boundary != checkout:
        return CanonicalRuleSpecCheckoutInspection(None, "git-boundary-mismatch")
    if git_boundary is None:
        return CanonicalRuleSpecCheckoutInspection(name, None)
    try:
        git_top_level = _git_top_level(str(checkout))
    except _GitProbeError as exc:
        return CanonicalRuleSpecCheckoutInspection(
            None, f"git-top-level-probe-{exc.category}"
        )
    if git_top_level is None:
        return CanonicalRuleSpecCheckoutInspection(None, "git-top-level-unavailable")
    if git_top_level is not None and git_top_level != checkout:
        return CanonicalRuleSpecCheckoutInspection(None, "git-top-level-mismatch")
    try:
        origin_name = _git_origin_repo_name(str(checkout))
    except _GitProbeError as exc:
        return CanonicalRuleSpecCheckoutInspection(
            None, f"git-origin-probe-{exc.category}"
        )
    if origin_name is not None and origin_name != name:
        return CanonicalRuleSpecCheckoutInspection(None, "git-origin-name-mismatch")
    return CanonicalRuleSpecCheckoutInspection(name, None)


def canonical_rulespec_root_identity(path: Path) -> str | None:
    """Return a stable identity for an exact canonical jurisdiction root.

    ``rulespec-us/us-co`` is returned for the direct ``us-co`` child of the
    canonical ``rulespec-us`` checkout.  Checkout roots, flat legacy roots,
    nested files, workspace directories, and aliased checkout names return
    ``None``.
    """

    lexical = _lexical_rulespec_path(path)
    if lexical is None:
        return None
    content_root = lexical.resolve()
    if not content_root.is_dir():
        return None
    jurisdiction = content_root.name
    checkout = content_root.parent
    expected_checkout = monorepo_checkout_name(jurisdiction)
    if checkout.name != expected_checkout:
        return None
    if (
        _canonical_country_checkout_name(checkout, allow_composition_specs=True)
        != expected_checkout
    ):
        return None
    country = jurisdiction_country(jurisdiction)
    if not _is_jurisdiction_dir_name(jurisdiction, country):
        return None
    return f"{expected_checkout}/{jurisdiction}"


def is_policy_repo_root(path: Path) -> bool:
    """Return True for an exact canonical country checkout root."""

    return _canonical_country_checkout_name(Path(path)) is not None


def is_composition_policy_repo_root(path: Path) -> bool:
    """Return True for an exact country checkout that may contain ProgramSpecs."""

    return (
        _canonical_country_checkout_name(Path(path), allow_composition_specs=True)
        is not None
    )


def is_rulespec_source_checkout_root(path: Path) -> bool:
    """Return True for an exact checkout that may own RuleSpec source roots."""

    return (
        _canonical_country_checkout_name(
            Path(path),
            allow_checkout_source_roots=True,
        )
        is not None
    )


def is_jurisdiction_content_root(path: Path) -> bool:
    """Return True for an exact direct jurisdiction child of a country checkout."""

    return canonical_rulespec_root_identity(path) is not None


def find_policy_repo_root(path: Path) -> Path | None:
    """Return the canonical jurisdiction content root containing ``path``."""

    lexical = _lexical_rulespec_path(path)
    if lexical is None:
        return None
    current = lexical.resolve()
    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        if canonical_rulespec_root_identity(candidate) is not None:
            return candidate
    return None


def canonical_rulespec_repo_name(path: Path) -> str | None:
    """Return the canonical import-repository name for ``path`` when known."""

    lexical = _lexical_rulespec_path(path)
    if lexical is None:
        return None
    current = lexical.resolve()
    content_root = find_policy_repo_root(current)
    if content_root is not None:
        return f"rulespec-{content_root.name}"
    return _canonical_country_checkout_name(current, allow_composition_specs=True)


def jurisdiction_content_dir(checkout: Path, prefix: str) -> Path:
    """Return ``prefix``'s direct root inside one canonical country checkout."""

    candidates = candidate_jurisdiction_content_dirs(checkout, prefix)
    if len(candidates) != 1:
        raise ValueError(
            f"{checkout} is not the canonical RuleSpec root for {prefix!r}"
        )
    return candidates[0]


def candidate_jurisdiction_content_dirs(base: Path, prefix: str) -> list[Path]:
    """Return the one canonical content-root candidate authorized by ``base``.

    ``base`` must be either the exact country checkout or the exact matching
    jurisdiction content root.  Workspace and sibling-checkout probing is not
    performed.  The returned direct child is not existence-checked.
    """

    lexical = _lexical_rulespec_path(base)
    if lexical is None:
        return []
    base = lexical.resolve()
    expected_checkout = monorepo_checkout_name(prefix)
    if (
        base.name == expected_checkout
        and _canonical_country_checkout_name(base, allow_composition_specs=True)
        == expected_checkout
    ):
        return [base / prefix]
    if canonical_rulespec_root_identity(base) == f"{expected_checkout}/{prefix}":
        return [base]
    return []


def resolve_jurisdiction_content_dir(
    bases: Iterable[Path],
    prefix: str,
) -> Path | None:
    """Return the first existing content root for ``prefix`` across ``bases``."""
    for base in bases:
        for candidate in candidate_jurisdiction_content_dirs(base, prefix):
            if candidate.is_dir():
                return candidate
    return None


def jurisdiction_subdir_names(
    checkout: Path,
    *,
    allow_composition_specs: bool = False,
) -> set[str]:
    """Return direct jurisdiction children of one canonical country checkout."""

    lexical = _lexical_rulespec_path(checkout)
    if lexical is None:
        return set()
    checkout = lexical.resolve()
    checkout_name = _canonical_country_checkout_name(
        checkout,
        allow_composition_specs=allow_composition_specs,
    )
    if checkout_name is None or not checkout.is_dir():
        return set()
    country = checkout_name.removeprefix("rulespec-")
    return {
        child.name
        for child in checkout.iterdir()
        if not child.is_symlink()
        and child.is_dir()
        and _is_jurisdiction_dir_name(child.name, country)
    }


def iter_jurisdiction_content_dirs(workspace_root: Path) -> list[tuple[str, Path]]:
    """Enumerate direct jurisdiction roots of one explicit country checkout."""

    lexical = _lexical_rulespec_path(workspace_root)
    if lexical is None:
        return []
    checkout = lexical.resolve()
    return [
        (name, checkout / name)
        for name in sorted(
            jurisdiction_subdir_names(checkout, allow_composition_specs=True)
        )
    ]


def _is_jurisdiction_dir_name(name: str, suffix: str) -> bool:
    """Return whether a directory name is a jurisdiction dir of ``rulespec-<suffix>``."""
    if re.fullmatch(r"[a-z]{2}", suffix) is None:
        return False
    return re.fullmatch(rf"{re.escape(suffix)}(?:-[a-z0-9]+)*", name) is not None


def _nearest_git_boundary(path: Path) -> Path | None:
    """Return the nearest lexical `.git` boundary without invoking Git."""

    for candidate in (path, *path.parents):
        marker = candidate / ".git"
        if marker.is_symlink():
            raise _GitProbeError(f"Git boundary is a symlink: {marker}")
        if marker.exists():
            return candidate
    return None


def _git_probe_timeout_seconds() -> float:
    """Use a per-attempt budget of at most five minutes for loaded hosts."""

    try:
        timeout = float(os.environ.get("AXIOM_ENCODE_GIT_PROBE_TIMEOUT_SECONDS", "10"))
    except ValueError:
        timeout = math.nan
    if not math.isfinite(timeout) or not 0 < timeout <= 300:
        raise _GitProbeError(
            "AXIOM_ENCODE_GIT_PROBE_TIMEOUT_SECONDS must be finite, positive, "
            "and at most 300 seconds",
            category="invalid-timeout",
        )
    return timeout


def _run_git_probe(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Retry one timeout without admitting an unchecked repository identity."""

    timeout = _git_probe_timeout_seconds()
    try:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )


@dataclass
class _GitAnswers:
    """Git's successful answers for one block, by checkout and question."""

    by_checkout: dict[str, dict[tuple[str, ...], subprocess.CompletedProcess[str]]] = (
        field(default_factory=dict)
    )
    closed: bool = False


# Git's answers for the length of one ``_one_git_answer_per_checkout`` block.
_GIT_ANSWERS: ContextVar[_GitAnswers | None] = ContextVar(
    "axiom_git_answers", default=None
)


@contextmanager
def _one_git_answer_per_checkout() -> Iterator[None]:
    """Ask Git once for a checkout's top level and once for its origin.

    For one short pass over the files of a directory. Only Git's own answers
    are kept, and only until the block ends: every check of a path, link or
    folder runs each time. So a change of what Git would answer is seen by the
    next pass, not by this one. A task that inherited the block's context asks
    Git itself after the block.
    """

    answers = _GitAnswers()
    token = _GIT_ANSWERS.set(answers)
    try:
        yield
    finally:
        answers.closed = True
        answers.by_checkout.clear()
        _GIT_ANSWERS.reset(token)


def _ask_git(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run one of the two identity probes, or return its answer in this block.

    After a failed call nothing is kept for that checkout, so the next look-up
    asks both questions again. An open routing cache or identity memo outlives
    the block and compares Git's answers before and after, so it always gets a
    new one.
    """

    answers = _GIT_ANSWERS.get()
    if (
        answers is None
        or answers.closed
        or _RULESPEC_ROUTING_CACHE.get() is not None
        or _CHECKOUT_IDENTITY_MEMO.get() is not None
    ):
        return _run_git_probe(command)
    checkout, question = command[2], tuple(command[3:])
    kept = answers.by_checkout.get(checkout, {}).get(question)
    if kept is not None:
        return kept
    try:
        completed = _run_git_probe(command)
    except BaseException:
        answers.by_checkout.pop(checkout, None)
        raise
    if completed.returncode == 0:
        answers.by_checkout.setdefault(checkout, {})[question] = completed
    else:
        answers.by_checkout.pop(checkout, None)
    return completed


def _git_top_level(root: str) -> Path | None:
    """Return the exact Git worktree root containing ``root``, when present."""

    try:
        completed = _ask_git(
            ["git", "-C", root, "rev-parse", "--show-toplevel"],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _GitProbeError(
            f"Could not inspect Git top-level for {root}",
            category=_git_probe_exception_category(exc),
        ) from exc
    if completed.returncode != 0:
        return None
    top_level = completed.stdout.strip()
    if not top_level:
        return None
    return Path(top_level).resolve()


def _git_origin_repo_name(root: str) -> str | None:
    """Best-effort repository basename from Git origin."""
    try:
        completed = _ask_git(
            ["git", "-C", root, "remote", "get-url", "origin"],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _GitProbeError(
            f"Could not inspect Git origin for {root}",
            category=_git_probe_exception_category(exc),
        ) from exc
    if completed.returncode != 0:
        return None
    remote = completed.stdout.strip().rstrip("/")
    if not remote:
        return None
    name = remote.rsplit("/", 1)[-1]
    return name.removesuffix(".git") or None


def _git_config_input_paths(root: str) -> tuple[Path, ...]:
    """Return loaded configs and every configured include target.

    Git omits missing, empty, and inactive conditional include files from its
    origin list. Include directives still appear in their containing config,
    so collect their resolved targets from the same bounded Git probe.
    """

    custom_config_environment = {
        name
        for name in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM")
        if name in os.environ
    }
    if custom_config_environment:
        raise _GitProbeError(
            f"Custom Git configuration environment observed for {root}",
            category="custom-config-environment",
        )
    system_config_inputs = _git_system_config_input_paths(root)
    try:
        completed = _run_git_probe(
            [
                "git",
                "-C",
                root,
                "config",
                "--show-origin",
                "--null",
                "--list",
            ],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _GitProbeError(
            f"Could not inspect Git configuration inputs for {root}",
            category=_git_probe_exception_category(exc),
        ) from exc
    if completed.returncode != 0:
        raise _GitProbeError(
            f"Could not inspect Git configuration inputs for {root}",
            category="unavailable",
        )
    fields = completed.stdout.removesuffix("\0").split("\0")
    if len(fields) % 2 != 0:
        raise _GitProbeError(
            f"Could not parse Git configuration inputs for {root}",
            category="invalid-output",
        )
    inputs = set(system_config_inputs)
    for origin, setting in zip(fields[::2], fields[1::2], strict=True):
        if not origin.startswith("file:"):
            raise _GitProbeError(
                f"Non-file Git configuration observed for {root}",
                category="non-file-config",
            )
        key, separator, value = setting.partition("\n")
        normalized_key = key.casefold()
        is_include = separator and (
            normalized_key == "include.path"
            or (
                normalized_key.startswith("includeif.")
                and normalized_key.endswith(".path")
            )
        )
        origin_path = _git_config_file_path(root, origin.removeprefix("file:"))
        if origin_path is None:
            raise _GitProbeError(
                f"Could not resolve Git configuration input for {root}",
                category="invalid-config-path",
            )
        inputs.add(origin_path)
        if not is_include:
            continue
        include_path = _git_config_file_path(
            str(origin_path.parent),
            value,
        )
        if include_path is None:
            raise _GitProbeError(
                f"Could not resolve Git configuration include for {root}",
                category="invalid-include-path",
            )
        inputs.add(include_path)
        if len(inputs) > 1024:
            raise _GitProbeError(
                f"Too many Git configuration inputs for {root}",
                category="input-limit",
            )
    return tuple(sorted(inputs, key=str))


def _git_system_config_input_paths(root: str) -> tuple[Path, ...]:
    """Return Git's platform-specific system config candidates, even if absent."""

    try:
        completed = _run_git_probe(
            ["git", "-C", root, "var", "GIT_CONFIG_SYSTEM"],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _GitProbeError(
            f"Could not inspect Git system configuration inputs for {root}",
            category=_git_probe_exception_category(exc),
        ) from exc
    raw_paths = completed.stdout.splitlines()
    if completed.returncode != 0 or not raw_paths or len(raw_paths) > 16:
        raise _GitProbeError(
            f"Could not inspect Git system configuration inputs for {root}",
            category="unavailable",
        )
    paths = tuple(_git_config_file_path(root, raw_path) for raw_path in raw_paths)
    if any(path is None for path in paths):
        raise _GitProbeError(
            f"Could not resolve Git system configuration input for {root}",
            category="invalid-config-path",
        )
    return tuple(path for path in paths if path is not None)


def _git_config_file_path(base: str, raw_path: str) -> Path | None:
    """Resolve one Git config path without accepting aliases or expansions."""

    if not raw_path or "\0" in raw_path or raw_path.startswith("%("):
        return None
    try:
        path = Path(raw_path).expanduser()
    except (KeyError, RuntimeError):
        return None
    if not path.is_absolute():
        path = Path(base) / path
    return _lexical_rulespec_path(Path(os.path.abspath(path)))


def _git_probe_exception_category(exc: BaseException) -> str:
    """Return a bounded, non-secret category for a failed Git process launch."""

    if isinstance(exc, subprocess.TimeoutExpired):
        return "timeout"
    if isinstance(exc, OSError):
        return f"oserror-{exc.errno}" if exc.errno is not None else "oserror"
    return "subprocess-error"
