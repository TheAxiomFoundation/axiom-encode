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
  named by ``AXIOM_ENCODE_RUN_LOG_DIR``, and the corpus, engine, composer and
  dependency checkouts (engine binding and corpus materialization write
  there); and a checkout inside the output directory.

Every path is resolved once: ``~`` is expanded, then symlinks are resolved
before ``..`` is collapsed (``os.path.realpath``). The resolved paths replace
``args.policy_repo_path``, ``args.output`` and ``args.db``, so the guard and
every later writer use the same path objects. The run-log directory is set to
``<output>/run-logs`` (also when the process runs inside the checkout, where
the default run-log directory would be).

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
blocks. ``supabase_sync`` and ``local_run_sync`` skip every run whose outcome
carries that identity (:func:`is_replacement_trial_run`).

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
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "REPLACEMENT_TRIAL_MARKER_FILE",
    "REPLACEMENT_TRIAL_RUN_LOG_DIR",
    "REPLACEMENT_TRIAL_SCHEMA",
    "REPLACEMENT_TRIAL_STATUS",
    "check_replacement_trial_request",
    "is_replacement_trial",
    "is_replacement_trial_run",
    "mark_replacement_trial_outcome",
    "refuse_replacement_trial_seed",
    "write_replacement_trial_marker",
]

REPLACEMENT_TRIAL_MARKER_FILE = "replacement-trial.json"
REPLACEMENT_TRIAL_RUN_LOG_DIR = "run-logs"
REPLACEMENT_TRIAL_SCHEMA = "axiom-encode/replacement-trial/v1"
REPLACEMENT_TRIAL_STATUS = "replacement_trial"

_RUN_LOG_ENV = "AXIOM_ENCODE_RUN_LOG_DIR"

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
    """Return whether a recorded encoding run is a replacement trial."""

    outcome = getattr(run, "outcome", None)
    if not isinstance(outcome, Mapping):
        return False
    return (
        "replacement_trial" in outcome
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
    for attribute, flag in _TRIAL_WRITABLE_ROOT_OPTIONS:
        value = getattr(args, attribute, None)
        values = value if isinstance(value, (list, tuple)) else (value,)
        for item in values:
            if isinstance(item, (str, os.PathLike)):
                _refuse_inside_checkout(_resolved(item), checkout, flag)
    temporary = [tempfile.gettempdir()]
    if os.environ.get("TMPDIR"):
        temporary.append(os.environ["TMPDIR"])
    for item in temporary:
        _refuse_inside_checkout(_resolved(item), checkout, "the temporary directory")
    _refuse_inside_checkout(_resolved(Path.home()), checkout, "the home directory")
    configured_run_log = os.environ.get(_RUN_LOG_ENV)
    if configured_run_log:
        _refuse_inside_checkout(
            _resolved(configured_run_log), checkout, f"{_RUN_LOG_ENV}"
        )

    # From here on every reader and writer uses these exact paths.
    args.policy_repo_path = checkout
    args.output = output
    args.db = database
    os.environ[_RUN_LOG_ENV] = str(output / REPLACEMENT_TRIAL_RUN_LOG_DIR)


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
