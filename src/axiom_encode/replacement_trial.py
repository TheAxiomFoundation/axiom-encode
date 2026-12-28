"""Run a replacement encode as a local trial: the target is named, nothing applies.

``encode --replace-rulespec-path`` points the encode at a module that is
already in the RuleSpec checkout. The workspace then gets that module as the
existing target, so the importer interface, the stating-text report and the
replacement context are built as in a real replacement. Without this module
the flag requires ``--apply``.

``--replacement-trial`` allows the flag without ``--apply``.

Refusals, all before any write and before any model call
(:func:`check_replacement_trial_request`):

* ``--apply`` and every option that only an apply, a signing lane or a later
  repair reads (legacy replacement, scheduled dependents, the rejected
  candidate bundle, the required review, producer guidance, tests-only
  repair); a trial also requires ``--mode repo-augmented`` and ``--no-sync``;
* an ``--output`` directory that exists and is not empty;
* a ``--db`` path that exists (a trial database is always fresh, so it cannot
  be a hard link to another database);
* any write destination of the run that lies inside the RuleSpec checkout:
  the output directory, the database, the temporary directory (validation
  overlays, Codex temporary files), the home directory, a run-log directory
  named by ``AXIOM_ENCODE_RUN_LOG_DIR``, the corpus, engine, composer and
  dependency checkouts, and every build or cache location that a tool takes
  from the environment (``CARGO_HOME``, ``CARGO_TARGET_DIR``, ``RUSTUP_HOME``,
  ``XDG_*``, uv, pip, Go, Codex and npm caches, ``TEMP``, ``TMP``); and a
  checkout inside the output directory.

Every path is resolved once: ``~`` is expanded, then symlinks are resolved
before ``..`` is collapsed (``os.path.realpath``). The resolved values replace
the arguments that later components read (``policy_repo_path``, ``output``,
``db``, ``corpus_path``, ``axiom_rules_path``, ``axiom_compose_path``,
``rulespec_dependency_root``) and the environment they read (``TMPDIR``,
``AXIOM_ENCODE_RUN_LOG_DIR``), so a guard and its writer cannot see different
paths. The temporary directory is found without ``tempfile.gettempdir()``,
which writes a probe file before any check could run. Run logs go to
``<output>/run-logs`` (also when the process runs inside the checkout, where
the default run-log directory would be).

A trial requires ``sys.dont_write_bytecode``. The signing supervisor starts
the trusted Python with ``-I -S -B``; ``-I`` ignores
``PYTHONDONTWRITEBYTECODE=1``, so only ``-B`` sets it there. Python writes bytecode while it imports, before
any check of this module runs, so the guarantee that nothing is written to the
checkout holds only for invocations that meet this precondition. A
non-compliant invocation is refused, but Python may already have written
bytecode at its configured cache location (``PYTHONPYCACHEPREFIX`` or
``__pycache__`` beside the imported sources) before the refusal.

The temporary directory must exist and be writable (a permission check, never
a probe write); ``tempfile.tempdir`` is then always set to it.

A trial never builds the engine: it sets ``AXIOM_ENCODE_REFUSE_ENGINE_BUILD``,
so the engine binding accepts only a binary that already carries a verified
receipt for the pin and fails instead of running cargo. The composer is always
an explicit executable and is never built.

The marker (:func:`write_replacement_trial_marker`) is written at the root of
the output directory immediately before the model call, after all
preconditions; a refused trial leaves its output directory absent or empty.
``encode --repair-candidate-root`` refuses a root under a marker (lexical and
symlink-resolved parents), also when the whole output directory was moved
with its marker. The marker does NOT detect candidate files that were copied
elsewhere, a candidate subtree moved out of the output directory, or a deleted
marker: it is a guard against accidental reuse, not a security boundary.

The outcome (:func:`mark_replacement_trial_outcome`) is recorded with
``status: replacement_trial``, ``final_success: false`` and a
``replacement_trial`` record, also for a trial that the pre-encode gate
blocks. ``EncodingDB`` stamps the trial identity into every run row of the
trial database at its first insert, so no committed row lacks it.
``supabase_sync`` and ``local_run_sync`` skip every run whose outcome carries
that identity (:func:`is_replacement_trial_run`).

A non-apply encode writes nothing to the checkout (validation copies it to a
temporary overlay), writes no encoding manifest and produces no signing input.
Promotion (``promote-reviewed-candidate``) reads only a module committed at an
allowlisted reviewed head of a RuleSpec checkout, never an encode output
directory. Offline ``admission-score`` can score trial bytes, but it produces
no signature, no installation and no apply manifest.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "REFUSE_ENGINE_BUILD_ENV",
    "REPLACEMENT_TRIAL_MARKER_FILE",
    "REPLACEMENT_TRIAL_RUN_LOG_DIR",
    "REPLACEMENT_TRIAL_SCHEMA",
    "REPLACEMENT_TRIAL_STATUS",
    "check_replacement_trial_request",
    "is_replacement_trial",
    "is_replacement_trial_run",
    "mark_replacement_trial_outcome",
    "refuse_replacement_trial_seed",
    "replacement_trial_identity_for_database",
    "write_replacement_trial_marker",
]

REPLACEMENT_TRIAL_MARKER_FILE = "replacement-trial.json"
REPLACEMENT_TRIAL_RUN_LOG_DIR = "run-logs"
REPLACEMENT_TRIAL_SCHEMA = "axiom-encode/replacement-trial/v1"
REPLACEMENT_TRIAL_STATUS = "replacement_trial"

_RUN_LOG_ENV = "AXIOM_ENCODE_RUN_LOG_DIR"
# Read by ``engine_binding.resolve_pinned_engine_binary``: when set to "1",
# a missing receipted binary fails instead of starting a pinned cargo build.
REFUSE_ENGINE_BUILD_ENV = "AXIOM_ENCODE_REFUSE_ENGINE_BUILD"

# Build and cache locations that tools choose from the environment. With no
# engine build (REFUSE_ENGINE_BUILD_ENV) cargo and rustup never run; the
# variables are still refused inside the checkout so that no tool of the run
# (Codex CLI, Node, Python, Go, uv, pip) caches there.
_TRIAL_CACHE_ENVIRONMENT: tuple[str, ...] = (
    "CARGO_HOME",
    "CARGO_TARGET_DIR",
    "RUSTUP_HOME",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "UV_CACHE_DIR",
    "PIP_CACHE_DIR",
    "PYTHONPYCACHEPREFIX",
    "GOCACHE",
    "GOMODCACHE",
    "GOPATH",
    "CODEX_HOME",
    "NPM_CONFIG_CACHE",
    "npm_config_cache",
    "TEMP",
    "TMP",
)

# Resolved database path -> trial identity, for every database this process
# opened for a trial. ``EncodingDB`` stamps the identity into each run row at
# its first insert.
_TRIAL_DATABASES: dict[str, dict] = {}

# Options that an apply, a signing lane or a later repair reads. A trial
# refuses each one when it is set (not None, not False, not empty).
_TRIAL_REFUSED_OPTIONS: tuple[tuple[str, str], ...] = (
    ("apply", "--apply"),
    ("replace_legacy_rulespec_path", "--replace-legacy-rulespec-path"),
    ("legacy_dependent_rulespec_path", "--legacy-dependent-rulespec-path"),
    (
        "legacy_exact_dependent_rulespec_path",
        "--legacy-exact-dependent-rulespec-path",
    ),
    (
        "legacy_retained_successor_rulespec_path",
        "--legacy-retained-successor-rulespec-path",
    ),
    ("scheduled_dependent_rulespec_path", "--scheduled-dependent-rulespec-path"),
    ("apply_target_only", "--apply-target-only"),
    ("allow_shrink", "--allow-shrink"),
    ("emit_final_rejected_candidate", "--emit-final-rejected-candidate"),
    ("require_review", "--require-review"),
    ("producer_review_guidance_ref", "--producer-review-guidance-ref"),
    ("repair_candidate_tests_only", "--repair-candidate-tests-only"),
    ("preserve_repair_companion", "--preserve-repair-companion"),
)

# Directory arguments whose checkouts the run may write to (engine binding,
# corpus materialization, composer runtime). None of them may lie inside the
# RuleSpec checkout.
_TRIAL_WRITABLE_ROOT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("corpus_path", "--corpus-path"),
    ("axiom_rules_path", "--axiom-rules-engine-path"),
    ("axiom_compose_path", "--axiom-compose-path"),
    ("rulespec_dependency_root", "--rulespec-dependency-root"),
)


def is_replacement_trial(args: Any) -> bool:
    """Return whether this encode is a replacement trial."""

    return getattr(args, "replacement_trial", False) is True


def is_replacement_trial_run(run: Any) -> bool:
    """Return whether a recorded encoding run is a replacement trial.

    An encode of one paragraph of a split (``encode --split-section-file``) is
    one too: it stands for a part of a landed section, and nothing lands it.
    """

    outcome = getattr(run, "outcome", None)
    if not isinstance(outcome, Mapping):
        return False
    return (
        "replacement_trial" in outcome
        or "split_offer" in outcome
        or outcome.get("status") == REPLACEMENT_TRIAL_STATUS
    )


def _option_is_set(value: object) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (list, tuple)) and not value:
        return False
    return True


def _resolved(path: object) -> Path:
    """Expand ``~``, then resolve symlinks before ``..`` (``realpath``)."""

    return Path(os.path.realpath(os.path.expanduser(os.fspath(path))))  # type: ignore[arg-type]


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _refuse_inside_checkout(path: Path, checkout: Path, what: str) -> None:
    if _inside(path, checkout):
        raise ValueError(
            f"encode --replacement-trial refuses {what} inside the RuleSpec checkout"
        )


def check_replacement_trial_request(args: Any) -> None:
    """Refuse a trial that could write to the checkout or hand on its result.

    For a valid trial, replace ``args.policy_repo_path``, ``args.output`` and
    ``args.db`` with their resolved paths and set the run-log directory under
    the output directory. Writes nothing. Does nothing for an encode that is
    not a trial.
    """

    if not is_replacement_trial(args):
        return
    if getattr(args, "replace_rulespec_path", None) is None:
        raise ValueError("encode --replacement-trial requires --replace-rulespec-path")
    for attribute, flag in _TRIAL_REFUSED_OPTIONS:
        if _option_is_set(getattr(args, attribute, None)):
            raise ValueError(f"encode --replacement-trial cannot be used with {flag}")
    if getattr(args, "mode", None) != "repo-augmented":
        raise ValueError("encode --replacement-trial requires --mode repo-augmented")
    if getattr(args, "sync", True) is not False:
        raise ValueError("encode --replacement-trial requires --no-sync")
    if sys.dont_write_bytecode is not True:
        # Python writes bytecode while importing, before any check here can
        # run, so the only safe form is a process that never writes it.
        raise ValueError(
            "encode --replacement-trial requires a process that writes no "
            "Python bytecode; start it with -B, or with "
            "PYTHONDONTWRITEBYTECODE=1 when it does not run with -I"
        )
    if getattr(args, "db", None) is None:
        raise ValueError("encode --replacement-trial requires --db")

    checkout = _resolved(args.policy_repo_path)
    if not checkout.is_dir():
        raise ValueError("encode --replacement-trial requires an existing checkout")
    output = _resolved(args.output)
    database = _resolved(args.db)

    if _inside(output, checkout) or _inside(checkout, output):
        raise ValueError(
            "encode --replacement-trial requires an --output directory "
            "outside the RuleSpec checkout"
        )
    if os.path.lexists(output) and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            "encode --replacement-trial requires a new or empty --output directory"
        )
    _refuse_inside_checkout(database, checkout, "a --db file")
    if os.path.lexists(os.path.expanduser(os.fspath(args.db))) or os.path.lexists(
        database
    ):
        raise ValueError(
            "encode --replacement-trial requires a --db path that does not exist"
        )
    resolved_roots: dict[str, object] = {}
    for attribute, flag in _TRIAL_WRITABLE_ROOT_OPTIONS:
        value = getattr(args, attribute, None)
        if isinstance(value, (list, tuple)):
            items = [_resolved(item) for item in value]
            for item in items:
                _refuse_inside_checkout(item, checkout, flag)
            resolved_roots[attribute] = type(value)(items)
        elif isinstance(value, (str, os.PathLike)):
            item = _resolved(value)
            _refuse_inside_checkout(item, checkout, flag)
            resolved_roots[attribute] = item
    temporary = _trial_temporary_directory()
    _refuse_inside_checkout(temporary, checkout, "the temporary directory")
    _refuse_inside_checkout(_resolved(Path.home()), checkout, "the home directory")
    configured_run_log = os.environ.get(_RUN_LOG_ENV)
    if configured_run_log:
        _refuse_inside_checkout(
            _resolved(configured_run_log), checkout, f"{_RUN_LOG_ENV}"
        )
    for name in _TRIAL_CACHE_ENVIRONMENT:
        value = os.environ.get(name)
        if value:
            _refuse_inside_checkout(_resolved(value), checkout, name)

    # Every check passed. From here on every reader and writer uses these
    # exact resolved values: the arguments and the environment are replaced.
    args.policy_repo_path = checkout
    args.output = output
    args.db = database
    for attribute, value in resolved_roots.items():
        setattr(args, attribute, value)
    os.environ["TMPDIR"] = str(temporary)
    # Always pinned, so a later tempfile.gettempdir() can never fall back to
    # another candidate (the current directory last of all).
    tempfile.tempdir = str(temporary)
    os.environ[_RUN_LOG_ENV] = str(output / REPLACEMENT_TRIAL_RUN_LOG_DIR)
    # No pinned engine build: a trial binds an already receipted binary only.
    os.environ[REFUSE_ENGINE_BUILD_ENV] = "1"
    _TRIAL_DATABASES[str(database)] = {
        "schema": REPLACEMENT_TRIAL_SCHEMA,
        "replace_rulespec_path": Path(args.replace_rulespec_path).as_posix(),
        "applies": False,
    }


def _trial_temporary_directory() -> Path:
    """The temporary directory the run will use, found without probing it.

    ``tempfile.gettempdir()`` writes a probe file into its first candidate, so
    it is never called before the containment check. The already cached
    ``tempfile.tempdir`` wins; otherwise ``TMPDIR``, ``TEMP``, ``TMP`` and the
    platform directories are tried in ``tempfile``'s order (the current
    directory is never a candidate).
    """

    if tempfile.tempdir is not None:
        candidates = [tempfile.tempdir]
    else:
        candidates = [os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")]
        candidates += ["/tmp", "/var/tmp", "/usr/tmp"]
    for candidate in candidates:
        if not candidate:
            continue
        resolved = _resolved(candidate)
        # A permission check, not a probe write.
        if resolved.is_dir() and os.access(resolved, os.W_OK | os.X_OK):
            return resolved
    raise ValueError(
        "encode --replacement-trial found no existing writable temporary directory"
    )


def replacement_trial_identity_for_database(db_path: object) -> dict | None:
    """The trial identity of a database this process opened for a trial."""

    if not _TRIAL_DATABASES:
        return None
    try:
        key = str(_resolved(db_path))
    except (TypeError, ValueError, OSError):
        return None
    identity = _TRIAL_DATABASES.get(key)
    return dict(identity) if identity is not None else None


def write_replacement_trial_marker(args: Any) -> None:
    """Write the marker at the root of the output directory (trial only).

    Called immediately before the model call, after every precondition.
    Idempotent: each try of the run writes the same bytes.
    """

    if not is_replacement_trial(args):
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema": REPLACEMENT_TRIAL_SCHEMA,
        "citation": str(getattr(args, "citation", "") or ""),
        "replace_rulespec_path": Path(args.replace_rulespec_path).as_posix(),
        "applies": False,
        "authorizes_signing": False,
        "note": (
            "Local replacement trial. The candidate under this directory was "
            "never applied and must not seed an apply or a promotion."
        ),
    }
    (output / REPLACEMENT_TRIAL_MARKER_FILE).write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def refuse_replacement_trial_seed(root: Path) -> None:
    """Refuse a repair-candidate root that a replacement trial wrote.

    The trial writes its marker at the root of its output directory, and the
    candidate lies below it, so the root and each of its parents are checked,
    both as given and with symlinks resolved.
    """

    lexical = Path(os.path.abspath(os.path.expanduser(os.fspath(root))))
    for candidate in (lexical, _resolved(root)):
        for directory in (candidate, *candidate.parents):
            marker = directory / REPLACEMENT_TRIAL_MARKER_FILE
            if marker.exists() or marker.is_symlink():
                raise ValueError(
                    "encode --repair-candidate-root is inside the output of a "
                    "replacement trial; a trial candidate cannot seed an encode"
                )


def mark_replacement_trial_outcome(args: Any, outcome: dict) -> None:
    """Record a trial outcome so that no reader takes it as a landing result."""

    if not is_replacement_trial(args):
        return
    outcome["replacement_trial"] = {
        "schema": REPLACEMENT_TRIAL_SCHEMA,
        "replace_rulespec_path": Path(args.replace_rulespec_path).as_posix(),
        "validation_status": outcome.get("status"),
        "applies": False,
    }
    outcome["status"] = REPLACEMENT_TRIAL_STATUS
    outcome["final_success"] = False
    print(
        "  replacement_trial=not_applied "
        f"validation_status={outcome['replacement_trial']['validation_status']}"
    )
