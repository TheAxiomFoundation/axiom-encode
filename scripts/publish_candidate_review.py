"""Publish the review result of one candidate head as a commit status.

Run on the review machine, after ``axiom-encode review-record create`` wrote
one record file for each unit and the candidate pull request body shows the
rendered records. NOBODY IS ENROLLED: until an account is in
``auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS`` this script refuses before
it reads the candidate or posts anything. It still enters the reviews it was
given in the ledger first: a review that was made counts.

It creates exactly one status on the exact head commit (context
``axiom/candidate-review``): ``success`` when every record passed, otherwise
``failure``. The description names the digest of the records; for a
reviewed replacement (``--replacement-binding``, one record) the digest of
the record and its replacement review binding (a failed replacement review
has no binding: publish it without ``--replacement-binding``, as a
``failure`` status that uses the head's one review). It refuses
when the head already has a trusted status, when a record is not for the
bytes committed at the head, when the body shows other records, and when the
ledger says that these bytes or this module were reviewed before
(docs/automatic-promotion-signing.md, "The trusted review step").

``--through-app`` is for an enrolled GitHub App, whose key this machine does not
have. The run then makes the same plan with the same ledger, writes the ledger,
and dispatches ``candidate-review-publish.yml`` with the state and the
description that the record files give; the workflow writes the status only when
its own plan gives the same two values. The logged-in account must be an
enrolled signing owner. After a fixed wait the run reads the statuses of the
head once. It refuses when the status is not there; the same command with the
same record files is then safe to repeat: it dispatches again or finds the
status, and it counts no new review.

GitHub is reached only through the ``gh`` command of the logged-in account;
the script reads no token and prints none. The ledger is the review machine's
own file: keep it outside every repository checkout.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_SHA = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"TheAxiomFoundation/rulespec-[a-z]{2}")

# The App's workflow, and the one repository that the App is installed on.
APP_WORKFLOW = (
    "/repos/TheAxiomFoundation/axiom-encode/actions/workflows/"
    "candidate-review-publish.yml/dispatches"
)
APP_REPOSITORY = "TheAxiomFoundation/rulespec-us"
# From the dispatch to the one read of the result: longer than a normal run.
READ_BACK_SECONDS = 240

Api = Callable[..., object]


def gh_api(path: str, *, method: str = "GET", fields: dict | None = None) -> object:
    """One GitHub API call through ``gh``; raises when it does not succeed."""

    command = ["gh", "api", "--method", method, path.lstrip("/")]
    for name, value in (fields or {}).items():
        command += ["-f", f"{name}={value}"]
    done = subprocess.run(command, check=False, capture_output=True, text=True)
    if done.returncode != 0:
        # The words of ``gh``, not the command: it holds every field.
        reason = " ".join(done.stderr.split())[:500] or f"exit {done.returncode}"
        raise RuntimeError(f"{method} {path} failed: {reason}")
    # A dispatch answers with no text.
    return json.loads(done.stdout) if done.stdout.strip() else None


def _committed(repo: Path, head: str, path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{head}:{path}"],
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )


def _write_ledger(path: Path, ledger: dict) -> None:
    """Replace the ledger file in one step."""

    handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(ledger, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(name, path)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


def publish(
    *,
    repository: str,
    pull_request: int,
    head: str,
    repo: Path,
    record_files: list[Path],
    ledger_path: Path,
    api: Api,
    new_ledger: bool = False,
    replacement_binding_file: Path | None = None,
    through_app: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Publish the status and return the payload. Raises on every refusal.

    The ledger must exist, unless ``new_ledger`` says that this run creates
    it: a wrong path must not silently start an empty ledger, which would
    allow every review again.
    """

    from axiom_encode import candidate_review_record as crr
    from axiom_encode import candidate_review_status as crs

    # Every record file that loads is counted below, also when another one
    # does not load: one unreadable file must not leave the others uncounted.
    records = []
    unreadable: list[str] = []
    for path in record_files:
        try:
            records.append(crr.load_record_file_text(path.read_text(encoding="utf-8")))
        except (crr.ReviewRecordError, OSError, UnicodeDecodeError) as exc:
            unreadable.append(f"{path.name}: {exc}")
    # A symlink and its target must share one lock and one file.
    ledger_path = ledger_path.resolve()
    # One publisher at a time, from the existence check and the read of the
    # ledger to the status: two runs must not both plan from the same
    # earlier ledger, and two first runs must not both start an empty one.
    lock_path = ledger_path.with_name(ledger_path.name + ".lock")
    # Never through a link and never truncated: the lock file is only a lock.
    with os.fdopen(
        os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if new_ledger is ledger_path.exists():
            raise crs.PublishRefused(
                "the ledger exists already"
                if new_ledger
                else "the ledger file does not exist; create it with --new-ledger"
            )
        ledger = (
            crs.empty_ledger()
            if new_ledger
            else crs.load_ledger(ledger_path.read_text(encoding="utf-8"))
        )
        # Every review that was made counts, before any network read: the
        # body may already show it, and a refusal below (a malformed
        # repository or head, an account or a candidate that cannot be read, a new head, a closed candidate, a
        # list that was not read) must not leave it uncounted. A run that
        # stops before this point is repeated with the same record files.
        counted = crs.count_reviews(ledger, records)
        if new_ledger or counted != ledger:
            _write_ledger(ledger_path, counted)
        if unreadable:
            raise crs.PublishRefused(
                "a record file could not be read: " + "; ".join(unreadable)
            )
        if _REPOSITORY.fullmatch(repository) is None:
            raise crs.PublishRefused("the repository is not a RuleSpec repository")
        if _SHA.fullmatch(head) is None:
            raise crs.PublishRefused("the head is not a full commit SHA")
        app = crs.enrolled_app() if through_app else None
        if through_app and app is None:
            raise crs.PublishRefused("not exactly one GitHub App is enrolled")
        if through_app and repository != APP_REPOSITORY:
            raise crs.PublishRefused(f"the App writes only on {APP_REPOSITORY}")
        user = api("/user")
        if type(user) is not dict:
            raise crs.PublishRefused("the logged-in account could not be read")
        candidate = {
            "repository": repository,
            "pull_request": pull_request,
            "head": head,
            "repo": repo,
            "records": records,
            "ledger": counted,
            "ledger_path": ledger_path,
            "api": api,
            "replacement_binding_file": replacement_binding_file,
        }
        if app is None:
            publisher = crs.Publisher(
                user.get("id"), user.get("login"), user.get("type")
            )
            # Checked here, and again inside the plan: with nobody enrolled the
            # script stops here, before it reads the candidate.
            if not crs._enrolled(publisher):
                raise crs.PublishRefused(
                    "the logged-in account is not an enrolled review publisher"
                )
            return _plan_and_post(publisher=publisher, **candidate)
        _require_signing_owner(user)
        payload, dispatched = _plan_and_dispatch(publisher=app, **candidate)
    if dispatched:
        # Outside the lock: the ledger is written, and the workflow runs one
        # publication at a time for one head.
        sleep(READ_BACK_SECONDS)
        _read_back(api, repository, head, payload)
    return payload


def _require_signing_owner(user: dict) -> None:
    """The workflow refuses a dispatch by any other account; refuse it here."""

    from axiom_encode import candidate_review_status as crs
    from axiom_encode import reviewed_pr_admission as admission

    try:
        admission._enrolled_run_account({"user": user}, "user", "logged-in account")
    except admission.AdmissionError as exc:
        raise crs.PublishRefused(
            "the logged-in account is not an enrolled signing owner"
        ) from exc


def plan_candidate(
    *,
    repository: str,
    pull_request: int,
    head: str,
    repo: Path,
    records: list[dict] | None,
    ledger: dict,
    publisher: object,
    api: Api,
    replacement_binding_file: Path | None,
    head_statuses: tuple | None = None,
) -> object:
    """Read the candidate and return its ``Publication``, or refuse.

    It writes nothing. ``records`` are the review records to publish;
    ``None`` means the records that the pull request body shows (the App
    workflow, which has no record files). The plan is the same: it always
    publishes exactly what the body shows. ``head_statuses`` are the statuses
    of the head and whether that list is complete, when the caller read them.
    """

    from axiom_encode import candidate_review_record as crr
    from axiom_encode import candidate_review_status as crs

    pull = api(f"/repos/{repository}/pulls/{pull_request}")
    if type(pull) is not dict or pull.get("number") != pull_request:
        raise crs.PublishRefused("the candidate pull request could not be read")
    pull_head = pull.get("head")
    if type(pull_head) is not dict or pull_head.get("sha") != head:
        raise crs.PublishRefused("the candidate pull request head is not this head")
    # A candidate that the gate always refuses gets no review status: closed,
    # or with a head or base in a fork. Its reviews are already counted.
    names = []
    for side in (pull_head, pull.get("base")):
        repo_object = side.get("repo") if type(side) is dict else None
        names.append(
            repo_object.get("full_name") if type(repo_object) is dict else None
        )
    if pull.get("state") != "open" or names != [repository, repository]:
        raise crs.PublishRefused(
            "the candidate pull request is not open with its head and base in "
            "this repository"
        )
    body = pull.get("body")
    try:
        body_records = crr.extract_records("" if body is None else body)
    except crr.ReviewRecordError as exc:
        raise crs.PublishRefused(str(exc)) from exc
    if records is None:
        records = body_records
    replacement_binding = None
    if replacement_binding_file is not None:
        try:
            replacement_binding = json.loads(
                replacement_binding_file.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise crs.PublishRefused(
                "the replacement binding file is not readable JSON"
            ) from exc
    units = []
    for record in records:
        path = record.get("rulespec_path")
        citation = record.get("citation")
        if type(path) is not str or type(citation) is not str:
            raise crs.PublishRefused("a record names no module path or citation")
        if not path.endswith(".yaml") or path.endswith(".test.yaml"):
            raise crs.PublishRefused("a record names a path that is not a module")
        companion = path[: -len(".yaml")] + ".test.yaml"
        units.append(
            crs.CommittedUnit(
                citation=citation,
                module_path=path,
                module_sha256=hashlib.sha256(_committed(repo, head, path)).hexdigest(),
                companion_sha256=hashlib.sha256(
                    _committed(repo, head, companion)
                ).hexdigest(),
            )
        )
    statuses, complete = head_statuses or crs.read_statuses(api, repository, head)
    return crs.plan_publication(
        publisher=publisher,  # type: ignore[arg-type]
        units=units,
        records=records,
        body_records=body_records,
        statuses=statuses,
        statuses_complete=complete,
        ledger=ledger,
        replacement_binding=replacement_binding,
    )


def _plan_and_post(
    *,
    repository: str,
    head: str,
    ledger: dict,
    ledger_path: Path,
    api: Api,
    **candidate: object,
) -> dict:
    """Read the candidate, plan, record and post. Called under the lock."""

    plan = plan_candidate(
        repository=repository,
        head=head,
        ledger=ledger,
        api=api,
        **candidate,  # type: ignore[arg-type]
    )
    # The ledger first: a status that was created but not recorded could
    # be followed by a second review of the same bytes on another head.
    # If the request then fails, the same record is published again by
    # the next run.
    if plan.ledger != ledger:
        _write_ledger(ledger_path, plan.ledger)
    api(
        f"/repos/{repository}/statuses/{head}",
        method="POST",
        fields=plan.payload,
    )
    return plan.payload


def _plan_and_dispatch(
    *,
    repository: str,
    pull_request: int,
    head: str,
    ledger: dict,
    ledger_path: Path,
    api: Api,
    replacement_binding_file: Path | None,
    **candidate: object,
) -> tuple[dict, bool]:
    """Plan, record and dispatch the App's workflow. Called under the lock.

    Returns the planned payload and whether a run was dispatched. When the head
    already has exactly the planned status, an earlier run of the same record
    wrote it, and there is nothing to dispatch.
    """

    from axiom_encode import candidate_review_status as crs

    statuses, complete = crs.read_statuses(api, repository, head)
    trusted = crs.trusted_review_statuses(statuses)
    plan = plan_candidate(
        repository=repository,
        pull_request=pull_request,
        head=head,
        ledger=ledger,
        api=api,
        replacement_binding_file=replacement_binding_file,
        # Without the trusted ones, so that the plan states what they must be.
        head_statuses=(
            tuple(status for status in statuses if status not in trusted),
            complete,
        ),
        **candidate,  # type: ignore[arg-type]
    )
    if trusted and not _is_the_planned(trusted, plan.payload):
        raise crs.PublishRefused(
            "the head already has another review status by an enrolled publisher"
        )
    # The ledger first, as for a status that this script writes itself.
    if plan.ledger != ledger:
        _write_ledger(ledger_path, plan.ledger)
    if trusted:
        return plan.payload, False
    binding = (
        ""
        if replacement_binding_file is None
        else replacement_binding_file.read_text(encoding="utf-8")
    )
    api(
        APP_WORKFLOW,
        method="POST",
        fields={
            "ref": "main",
            "inputs[pull_request]": str(pull_request),
            "inputs[head]": head,
            "inputs[expected_state]": plan.payload["state"],
            "inputs[expected_description]": plan.payload["description"],
            "inputs[replacement_binding]": binding,
        },
    )
    return plan.payload, True


def _is_the_planned(trusted: list, payload: dict) -> bool:
    return [(status.state, status.description) for status in trusted] == [
        (payload["state"], payload["description"])
    ]


def _read_back(api: Api, repository: str, head: str, payload: dict) -> None:
    """One read: the head has exactly the planned trusted status, or refuse."""

    from axiom_encode import candidate_review_status as crs

    statuses, complete = crs.read_statuses(api, repository, head)
    trusted = crs.trusted_review_statuses(statuses)
    if complete is not True or not _is_the_planned(trusted, payload):
        raise crs.PublishRefused(
            "the workflow was dispatched, but the planned status is not on the "
            "head yet. Look at the run, then run the same command again with "
            "the same record files; that counts no new review"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--pull-request", required=True, type=int)
    parser.add_argument("--head", required=True)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--new-ledger", action="store_true")
    parser.add_argument("--record", required=True, type=Path, action="append")
    parser.add_argument(
        "--replacement-binding",
        type=Path,
        help="The <record>.replacement-binding.json of a reviewed replacement",
    )
    parser.add_argument(
        "--through-app",
        action="store_true",
        help="Dispatch the review status App's workflow (needs an enrolled App)",
    )
    args = parser.parse_args(argv)
    try:
        payload = publish(
            repository=args.repository,
            pull_request=args.pull_request,
            head=args.head,
            repo=args.repo,
            record_files=args.record,
            ledger_path=args.ledger,
            api=gh_api,
            new_ledger=args.new_ledger,
            replacement_binding_file=args.replacement_binding,
            through_app=args.through_app,
        )
    except Exception as exc:  # noqa: BLE001 - every failure refuses
        print(f"Review status not published: {exc}", file=sys.stderr)
        return 1
    print(f"Published {payload['state']}: {payload['description']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
