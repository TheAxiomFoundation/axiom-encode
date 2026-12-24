#!/usr/bin/env python3
"""Validate a reviewed-candidate promotion before the signing approval.

Two commands, both for ``targeted-signed-reencode.yml``:

``decide`` (the ``attempt_budget`` job) writes the job output
``reviewed_candidate_promotion=true|false``: whether the dispatch asks for a
reviewed-candidate promotion. That is the pull request wrapper of
``check_candidate_source_pin.py``, and also a plain v5 transaction with
``reviewed_candidate_promotion``, which uses a static admission record.

``run`` (the unprotected ``candidate_validation`` job) starts
``axiom-encode promote-reviewed-candidate --validate-only`` for the dispatched
unit, or for every unit of a multi-unit promotion, and exits with its status.
The verdict is a filter: the signing job validates the same bytes again.
Status 1 means that the validator refused the candidate. A call that cannot be
built is status 2, as for the command itself.

Standard library only, as ``decide`` runs without an environment.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

OUTPUT = "reviewed_candidate_promotion"
TRANSACTION_SCHEMA = "axiom-encode/atomic-source-transaction/v5"


def _source_pin_module():
    path = Path(__file__).resolve().with_name("check_candidate_source_pin.py")
    spec = importlib.util.spec_from_file_location("_candidate_source_pin", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load check_candidate_source_pin")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def is_promotion(source_bundle: str, pin) -> bool:
    """Whether the encode job would run ``promote-reviewed-candidate``."""

    if pin.is_promotion_request(source_bundle):
        return True
    try:
        payload = json.loads(source_bundle)
    except (ValueError, RecursionError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("schema") == TRANSACTION_SCHEMA
        and payload.get("reviewed_candidate_promotion") is True
    )


def decide(environment: Mapping[str, str]) -> str:
    """The output line of the attempt-budget job."""

    pin = _source_pin_module()
    promotion = is_promotion(pin.dispatched_source_bundle(environment), pin)
    return f"{OUTPUT}={'true' if promotion else 'false'}"


def validation_command(environment: Mapping[str, str]) -> list[str]:
    """The ``--validate-only`` call for the dispatch, or a refusal."""

    pin = _source_pin_module()
    source_bundle = pin.dispatched_source_bundle(environment)
    if not is_promotion(source_bundle, pin):
        raise ValueError("the dispatch is not a reviewed-candidate promotion")
    repository, ref, path, citation = pin.candidate_selector(environment)
    workspace = Path(environment["GITHUB_WORKSPACE"])
    command = [
        str(workspace / "axiom-encode/.venv/bin/axiom-encode"),
        "promote-reviewed-candidate",
        "--validate-only",
        "--repo",
        str(workspace / repository.rpartition("/")[2]),
        "--rulespec-path",
        path,
        "--citation",
        citation,
        "--reviewed-rulespec-ref",
        ref,
        "--axiom-rules-engine-path",
        str(workspace / "axiom-rules-engine"),
        "--corpus-path",
        str(workspace / "axiom-corpus"),
    ]
    if pin._names_units(source_bundle):
        for unit in pin.promotion_units(source_bundle, pin._admission_module()):
            command += ["--batch-unit", unit]
    for flag, name in (
        ("--corpus-release-public-key", "TRUST_CORPUS_RELEASE_ROOT"),
        ("--corpus-release-retired-public-key", "TRUST_RETIRED_CORPUS_RELEASE_ROOT"),
        ("--apply-public-key", "TRUST_APPLY_ROOT"),
        ("--eval-public-key", "TRUST_EVAL_ROOT"),
    ):
        # Without the corpus root the command itself refuses to start.
        if environment.get(name):
            command += [flag, environment[name]]
    return command


def main(argv: list[str]) -> int:
    if argv == ["decide"]:
        line = decide(os.environ)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line)
        return 0
    if argv == ["run"]:
        try:
            return subprocess.run(
                validation_command(os.environ), check=False
            ).returncode
        except Exception as exc:
            print(
                "candidate-validation: ERROR: no verdict on the candidate, no "
                f"attempt spent: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2
    print("usage: validate_promotion_candidate.py decide|run", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
