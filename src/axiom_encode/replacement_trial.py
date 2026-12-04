"""Run a replacement encode as a local trial: the target is named, nothing applies.

``encode --replace-rulespec-path`` points the encode at a module that is
already in the RuleSpec checkout. The workspace then gets that module as the
existing target, so the importer interface, the stating-text report and the
replacement context are built as in a real replacement. Without this module
the flag requires ``--apply``.

``--replacement-trial`` allows the flag without ``--apply``. The trial:

* refuses ``--apply`` and every option that only an apply, a signing lane or a
  later repair reads (legacy replacement, scheduled dependents, the rejected
  candidate bundle, the required review, producer guidance, tests-only repair);
* refuses an output directory or a run database inside the RuleSpec checkout,
  and a checkout inside the output directory, so the candidate and every
  report stay in the run's output directory;
* requires a new or empty output directory, so trial and ordinary candidates
  never share one tree, and requires ``--no-sync``, so a trial never reaches
  the shared telemetry as a failed run;
* writes a marker file at the root of the output directory before any model
  call. ``encode --repair-candidate-root`` refuses a root under a marker
  (lexical and symlink-resolved parents). This stops an accidental seed of a
  later ``encode --apply``; a copy of the files to another directory is not
  detected. A trial that a later precondition refuses keeps its marker, so
  rerun it with a new output directory;
* records the outcome with ``status: replacement_trial`` and
  ``final_success: false``. The validation verdict stays in
  ``standalone_validation_success`` and ``replacement_trial.validation_status``.
  A trial that the pre-encode gate blocks is recorded as
  ``pre_encode_blocked`` without this marking.

A non-apply encode never writes to the checkout, writes no encoding manifest
and produces no signing input; the trial keeps that path unchanged.
Promotion (``promote-reviewed-candidate``) reads only a module committed at an
allowlisted reviewed head of a RuleSpec checkout, never an encode output
directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

__all__ = [
    "REPLACEMENT_TRIAL_MARKER_FILE",
    "REPLACEMENT_TRIAL_SCHEMA",
    "REPLACEMENT_TRIAL_STATUS",
    "check_replacement_trial_request",
    "is_replacement_trial",
    "mark_replacement_trial_outcome",
    "refuse_replacement_trial_seed",
]

REPLACEMENT_TRIAL_MARKER_FILE = "replacement-trial.json"
REPLACEMENT_TRIAL_SCHEMA = "axiom-encode/replacement-trial/v1"
REPLACEMENT_TRIAL_STATUS = "replacement_trial"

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


def is_replacement_trial(args: Any) -> bool:
    """Return whether this encode is a replacement trial."""

    return getattr(args, "replacement_trial", False) is True


def _option_is_set(value: object) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (list, tuple)) and not value:
        return False
    return True


def _absolute(path: object) -> Path:
    return Path(os.path.abspath(Path(path))).resolve()  # type: ignore[arg-type]


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def check_replacement_trial_request(args: Any) -> None:
    """Refuse a trial that could write to the checkout or hand on its result.

    When the request is a valid trial, write the marker file at the root of
    the output directory. Does nothing for an encode that is not a trial.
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

    checkout = _absolute(args.policy_repo_path)
    output = _absolute(args.output)
    database = getattr(args, "db", None)
    if _inside(output, checkout) or _inside(checkout, output):
        raise ValueError(
            "encode --replacement-trial requires an --output directory "
            "outside the RuleSpec checkout"
        )
    if database is not None and _inside(_absolute(database), checkout):
        raise ValueError(
            "encode --replacement-trial requires a --db file outside the "
            "RuleSpec checkout"
        )
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            "encode --replacement-trial requires a new or empty --output directory"
        )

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
    candidate lies below it, so the root and each of its parents are checked.
    """

    lexical = Path(os.path.abspath(root))
    resolved = Path(os.path.realpath(root))
    for candidate in (lexical, resolved):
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
