"""Plan the review status that the candidate review App writes. No key here.

Runs in the first job of ``candidate-review-publish.yml``. It reads one
rulespec-us candidate with the job's read token and makes the plan with the
same functions as the review machine's publisher
(``publish_candidate_review.plan_candidate`` and
``candidate_review_status.plan_publication``). The records are the ones that
the pull request body shows. The second job, which holds the App's key, writes
exactly the planned status (``scripts/candidate_review_app.py``).

NOBODY IS ENROLLED: until ``auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS``
holds exactly one App, this refuses before it reads the candidate.

Three rules of this path (docs/automatic-promotion-signing.md, "The review
status App"):

* A record in a pull request body is not signed, and every account with write
  access can write one. So only a dispatch by an enrolled signing owner is
  accepted (``reviewed_pr_admission.TRUSTED_SIGNING_REVIEWERS``, the rule of
  the signing lane).
* The body can change after the dispatch. So the dispatch names the state and
  the description that the review machine got from the record files, and a plan
  that gives other values is refused.
* The one-review ledger is a file of the review machine. A hosted runner does
  not have it, so this plan starts from an empty one; the publisher script
  (``--through-app``) keeps the ledger before it dispatches. An owner who
  dispatches by hand goes past the ledger.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

REPOSITORY = "TheAxiomFoundation/rulespec-us"
READ_TOKEN_VARIABLE = "AXIOM_ADMISSION_READ_TOKEN"
PUBLICATION_SCHEMA = "axiom-encode/app-review-publication/v1"
# What GitHub says about this run.
RUN_VARIABLES = (
    "GITHUB_REPOSITORY",
    "GITHUB_EVENT_NAME",
    "GITHUB_REF",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_ACTOR",
    "GITHUB_TRIGGERING_ACTOR",
)


def require_owner_dispatch(run: dict, event: object) -> str:
    """The login of the enrolled owner who dispatched this first attempt."""

    from axiom_encode import reviewed_pr_admission as admission
    from axiom_encode.candidate_review_status import PublishRefused

    if (
        run.get("GITHUB_REPOSITORY") != "TheAxiomFoundation/axiom-encode"
        or run.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or run.get("GITHUB_REF") != "refs/heads/main"
    ):
        raise PublishRefused("this runs only by a dispatch on axiom-encode main")
    # On attempt 1 the account that started the attempt is the dispatcher.
    if run.get("GITHUB_RUN_ATTEMPT") != "1":
        raise PublishRefused("a re-run does not publish; dispatch the workflow again")
    if type(event) is not dict:
        raise PublishRefused("the event of this run was not read")
    try:
        _, login = admission._enrolled_run_account(event, "sender", "dispatch sender")
    except admission.AdmissionError as exc:
        raise PublishRefused(str(exc)) from exc
    if {run.get("GITHUB_ACTOR"), run.get("GITHUB_TRIGGERING_ACTOR")} != {login}:
        raise PublishRefused("the run's accounts are not the one dispatcher")
    return login


def plan(
    *,
    pull_request: int,
    head: str,
    repo: Path,
    binding: str,
    scratch: Path,
    api,
    expected: tuple[str, str],
) -> dict:
    """The planned publication for the key job. Raises on every refusal.

    ``expected`` is the state and the description that the dispatch names.
    """

    import publish_candidate_review as publisher

    from axiom_encode import candidate_review_status as crs

    app = crs.enrolled_app()
    if app is None:
        raise crs.PublishRefused("not exactly one GitHub App is enrolled")
    if publisher._SHA.fullmatch(head) is None:
        raise crs.PublishRefused("the head is not a full commit SHA")
    binding_file = None
    if binding:
        binding_file = scratch / "replacement-binding.json"
        binding_file.write_text(binding, encoding="utf-8")
    publication = publisher.plan_candidate(
        repository=REPOSITORY,
        pull_request=pull_request,
        head=head,
        repo=repo,
        records=None,
        ledger=crs.empty_ledger(),
        publisher=app,
        api=api,
        replacement_binding_file=binding_file,
    )
    payload = publication.payload
    if (payload["state"], payload["description"]) != expected:
        raise crs.PublishRefused(
            "the pull request body gives another result than the dispatch names; "
            "it does not show the records that the review machine published"
        )
    return {
        "schema": PUBLICATION_SCHEMA,
        "repository": REPOSITORY,
        "head": head,
        "payload": payload,
        "creator": {"id": app.id, "login": app.login},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    args = parser.parse_args(argv)
    # Out of the environment before ``git`` runs on the candidate's objects.
    token = os.environ.pop(READ_TOKEN_VARIABLE, "")

    from axiom_encode import reviewed_pr_admission as admission

    def read(path: str) -> object:
        return admission.github_json(path, token=token)

    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text("utf-8"))
        login = require_owner_dispatch(
            {name: os.environ.get(name, "") for name in RUN_VARIABLES}, event
        )
        with tempfile.TemporaryDirectory() as scratch:
            publication = plan(
                pull_request=int(os.environ["PULL_REQUEST"]),
                head=os.environ["HEAD_SHA"],
                repo=args.repo,
                binding=os.environ.get("REPLACEMENT_BINDING", ""),
                scratch=Path(scratch),
                api=read,
                expected=(
                    os.environ["EXPECTED_STATE"],
                    os.environ["EXPECTED_DESCRIPTION"],
                ),
            )
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            stream.write(f"publication={json.dumps(publication, sort_keys=True)}\n")
    except Exception as exc:  # noqa: BLE001 - every failure refuses
        print(f"Review status not planned: {exc}", file=sys.stderr)
        return 1
    print(f"Planned for {login}: {publication['payload']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
