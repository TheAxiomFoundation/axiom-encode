#!/usr/bin/env python3
"""Validate a reviewed-candidate promotion before the signing approval.

Two commands, both for ``targeted-signed-reencode.yml``:

``decide`` (the ``attempt_budget`` job) writes the job output
``reviewed_candidate_promotion=true|false``: whether the dispatch asks for a
reviewed-candidate promotion. The test is the one of
``check_candidate_source_pin.py``.

``run`` (the unprotected ``candidate_validation`` job) starts
``axiom-encode promote-reviewed-candidate --validate-only`` for the dispatched
unit, or for every unit of a multi-unit promotion, and exits with its status.
The verdict is a filter: the signing job validates the same bytes again.

Standard library only, as ``decide`` runs without an environment.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

OUTPUT = "reviewed_candidate_promotion"


def _source_pin_module():
    path = Path(__file__).resolve().with_name("check_candidate_source_pin.py")
    spec = importlib.util.spec_from_file_location("_candidate_source_pin", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load check_candidate_source_pin")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def decide(environment: Mapping[str, str]) -> str:
    """The output line of the attempt-budget job."""

    pin = _source_pin_module()
    promotion = pin.is_promotion_request(pin.dispatched_source_bundle(environment))
    return f"{OUTPUT}={'true' if promotion else 'false'}"


def validation_command(environment: Mapping[str, str]) -> list[str]:
    """The ``--validate-only`` call for the dispatch, or a refusal."""

    pin = _source_pin_module()
    source_bundle = pin.dispatched_source_bundle(environment)
    if not pin.is_promotion_request(source_bundle):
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
        return subprocess.run(validation_command(os.environ), check=False).returncode
    print("usage: validate_promotion_candidate.py decide|run", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
