"""Prepare selectors, never cached approval authority, on the main workflow."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

# The step variable that holds the job's read-only workflow token for the
# preflight admission. Only this step and the review-record reader set it.
READ_TOKEN_VARIABLE = "AXIOM_ADMISSION_READ_TOKEN"
# The protected runtime's interpreter. The publication recheck of a reviewed
# replacement runs the attested encoder's own run binding in it: the step's
# own interpreter has neither the package nor its dependencies.
TRUSTED_PYTHON = "/opt/axiom-verification/python/bin/python"
_REVALIDATE_REPLACEMENT = (
    "import json, sys\n"
    "from axiom_encode.runtime_attestation import "
    "load_trusted_runtime_attestation_document as load\n"
    "from axiom_encode.reviewed_replacement_run import "
    "revalidate_replacement_run\n"
    "_summary, payload = load(sys.argv[1])\n"
    "revalidate_replacement_run(payload['reviewed_replacement_run'])\n"
)


def load(name):
    path = Path(__file__).resolve().parents[1] / "src" / "axiom_encode" / f"{name}.py"
    spec = importlib.util.spec_from_file_location("_reviewed_pr_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "verify-publication"])
    parser.add_argument("--selector", type=Path)
    parser.add_argument(
        "--replacement-selector",
        type=Path,
        help="Where a reviewed replacement writes its run-scoped selector file",
    )
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--attestation", type=Path)
    args = parser.parse_args()
    admission = load("reviewed_pr_admission")
    if args.command == "verify-publication":
        payload = json.loads(args.attestation.read_text())
        if "reviewed_replacement_run" in payload:
            # A reviewed replacement (docs/reviewed-pr-promotion.md,
            # "Reviewed replacement (inactive)"): its own run admission, and
            # never together with a new-module admission.
            if "reviewed_pr_admission" in payload:
                raise ValueError(
                    "the runtime holds a new-module and a replacement admission"
                )
            revalidate_replacement_in_trusted_runtime(args.attestation)
            return
        admission.revalidate_admission(payload["reviewed_pr_admission"])
        return
    helper = load("prepare_signed_backfill")
    dispatch = json.loads(os.environ["DISPATCH_JSON"])
    raw = dispatch.get("source_bundle_json", "[]")
    outer = json.loads(raw)
    enabled = (
        isinstance(outer, dict)
        and outer.get("schema") == "axiom-encode/reviewed-pr-promotion/v1"
    )
    if enabled:
        transaction = helper.split_atomic_source_input(raw)
        allowed = {
            "citation",
            "country",
            "rulespec_ref",
            "pr_base_branch",
            "corpus_ref",
            "rules_engine_ref",
            "source_bundle_json",
            "replace_rulespec_path",
            "open_pr",
        }
        if any(
            value not in ("", "[]", False, None)
            for key, value in dispatch.items()
            if key not in allowed
        ):
            raise ValueError(
                "live PR promotion cannot mix generation, repair, imports or queue inputs"
            )
        if dispatch.get("open_pr") not in (True, "true"):
            raise ValueError("live PR promotion requires protected PR publication")
        if (
            os.environ.get("GITHUB_REPOSITORY") != "TheAxiomFoundation/axiom-encode"
            or os.environ.get("GITHUB_REF") != "refs/heads/main"
            or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        ):
            raise ValueError(
                "live PR promotion must run on the central main dispatch workflow"
            )
        batch_citations = transaction.get("promotion_units")
        replacement_request = transaction.get("promotion_replacement")
        if replacement_request is not None:
            write_replacement_selector(
                args, dispatch, transaction, replacement_request, helper
            )
            with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
                stream.write("enabled=true\nreplacement=true\n")
            return
        if batch_citations is None:
            selector = admission.PromotionSelector(
                country=dispatch["country"],
                pr=transaction["rulespec_pr"],
                head=dispatch["rulespec_ref"],
                citation=dispatch["citation"],
                rulespec_path=dispatch["replace_rulespec_path"],
                branch=dispatch["pr_base_branch"],
                actor=os.environ["DISPATCH_ACTOR"],
                run_id=os.environ["GITHUB_RUN_ID"],
            )
            if (
                str(helper.citation_rulespec_path(selector.citation))
                != selector.rulespec_path
            ):
                raise ValueError("live PR promotion requires its canonical source path")
            selector_payload = selector.__dict__
        else:
            # Several units in one candidate. The list names every unit; the
            # admission requires it to equal the candidate's change set, so it
            # cannot select a part of the candidate. The citation and path
            # inputs name one of the units.
            if admission.MULTI_UNIT_PROMOTION_ENABLED is not True:
                raise ValueError("multi-unit promotion is switched off")
            if dispatch["citation"] not in batch_citations or (
                str(helper.citation_rulespec_path(dispatch["citation"]))
                != dispatch["replace_rulespec_path"]
            ):
                raise ValueError(
                    "multi-unit promotion requires the citation input to be one "
                    "of its units, with its canonical source path"
                )
            selector = admission.selector_from_payload(
                {
                    "country": dispatch["country"],
                    "pr": transaction["rulespec_pr"],
                    "head": dispatch["rulespec_ref"],
                    "branch": dispatch["pr_base_branch"],
                    "actor": os.environ["DISPATCH_ACTOR"],
                    "run_id": os.environ["GITHUB_RUN_ID"],
                    "units": sorted(
                        (
                            {
                                "citation": citation,
                                "rulespec_path": str(
                                    helper.citation_rulespec_path(citation)
                                ),
                            }
                            for citation in batch_citations
                        ),
                        key=lambda unit: unit["rulespec_path"],
                    ),
                }
            )
            selector_payload = selector.payload()
        if (
            subprocess.check_output(
                ["git", "-C", str(args.repo), "rev-parse", "HEAD"],
                text=True,
                # git does not get the read token.
                env={
                    name: value
                    for name, value in os.environ.items()
                    if name != READ_TOKEN_VARIABLE
                },
            ).strip()
            != selector.head
        ):
            raise ValueError(
                "live PR promotion checkout differs from exact reviewed head"
            )
        # The preflight is the one process of a signing job that may wait for
        # the reset of the anonymous rate limit: no signing step has started.
        # It also waits when the budget left would not cover the later reads.
        # It reads with the job's read-only workflow token when its step
        # passes one (docs/reviewed-pr-promotion.md, "Which reads send a
        # credential"); without it, anonymously as before. Only this command
        # reads the variable: verify-publication above never does.
        admission.verify_reviewed_pr(
            selector,
            read_token=os.environ.get(READ_TOKEN_VARIABLE, ""),
            may_wait_for_reset=True,
            reserve_reads=admission.reads_after_preflight(
                len(selector.unit_selectors())
                if isinstance(selector, admission.BatchPromotionSelector)
                else 1,
                # The same parsed value the review-record switch step reads.
                review_records=transaction.get("promotion_review_record_required")
                is True,
            ),
        )
        with args.selector.open("x") as stream:
            json.dump(selector_payload, stream, sort_keys=True)
            stream.write("\n")
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        stream.write(f"enabled={'true' if enabled else 'false'}\n")


def replacement_run():
    """The run binding of a reviewed replacement, from the installed package.

    It imports its admission helpers relatively, so it is imported as part
    of ``axiom_encode`` (the locked preflight runtime installs the encoder
    at the exact commit), not loaded from its file alone.
    """
    import importlib

    return importlib.import_module("axiom_encode.reviewed_replacement_run")


def revalidate_replacement_in_trusted_runtime(attestation):
    """Recheck a provisioned replacement with the attested run binding.

    An isolated child of the protected interpreter reads the attestation
    itself and revalidates its run admission with the default anonymous
    reader; the step's read token is not passed to it.
    """
    completed = subprocess.run(
        [TRUSTED_PYTHON, "-I", "-B", "-c", _REVALIDATE_REPLACEMENT, str(attestation)],
        check=False,
        capture_output=True,
        text=True,
        # The recheck's reads retry within this; a hung read refuses.
        timeout=900,
        env={
            name: value
            for name, value in os.environ.items()
            if name != READ_TOKEN_VARIABLE
        },
    )
    if completed.returncode != 0:
        lines = [line for line in completed.stderr.splitlines() if line.strip()]
        raise ValueError(
            "reviewed replacement recheck refused: "
            + (lines[-1] if lines else "no reason given")
        )


def write_replacement_selector(args, dispatch, transaction, request, helper):
    """Preflight one reviewed replacement and write its selector file.

    The same live reads the root provisioner takes again: the signing run,
    its dispatcher, the reviews and the candidate admission. Switched off,
    the run binding refuses before any read (and the wrapper key is then
    refused earlier, as an unknown key).
    """
    run = replacement_run()
    if args.replacement_selector is None:
        raise ValueError("a reviewed replacement needs --replacement-selector")
    selector = run.RunSelector(
        country=dispatch["country"],
        pr=transaction["rulespec_pr"],
        head=dispatch["rulespec_ref"],
        citation=dispatch["citation"],
        rulespec_path=dispatch["replace_rulespec_path"],
        branch=dispatch["pr_base_branch"],
        actor=os.environ["DISPATCH_ACTOR"],
        run_id=os.environ["GITHUB_RUN_ID"],
    )
    if str(helper.citation_rulespec_path(selector.citation)) != selector.rulespec_path:
        raise ValueError("a reviewed replacement requires its canonical source path")
    if (
        subprocess.check_output(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"],
            text=True,
            env={
                name: value
                for name, value in os.environ.items()
                if name != READ_TOKEN_VARIABLE
            },
        ).strip()
        != selector.head
    ):
        raise ValueError(
            "reviewed replacement checkout differs from exact reviewed head"
        )
    payload = run.selector_file_payload(selector, request)
    # As for a new module: the admission reads send the step's read-only
    # token when it has one; one anonymous read then decides whether the
    # preflight waits for the reset of the budget the rest of the job uses.
    run.verify_replacement_run(
        selector,
        may_wait_for_reset=True,
        reserve_reads=run.reads_after_preflight(),
        read_token=os.environ.get(READ_TOKEN_VARIABLE, ""),
    )
    with args.replacement_selector.open("x") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
