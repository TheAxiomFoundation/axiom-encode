"""``axiom-encode queue``: the command surface of the central encode queue.

Machine commands print one JSON document on stdout. Exit codes: 0 done,
1 refused (the queue is unchanged, the reason is on stderr), 2 usage.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Set as AbstractSet
from datetime import datetime
from pathlib import Path
from typing import Any

from axiom_encode.encode_queue import build as queue_build
from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.service import EncodeQueue
from axiom_encode.encode_queue.store import (
    GitFetchStore,
    GitHubApiError,
    GitHubBranchStore,
    GitHubUnknownResult,
    LocalFileStore,
    QueueStore,
    ReadOnlyStore,
)

ENV_DIR = "AXIOM_ENCODE_QUEUE_DIR"
ENV_REPO = "AXIOM_ENCODE_QUEUE_REPO"
ENV_MACHINE = "AXIOM_ENCODE_QUEUE_MACHINE"
ENV_PERSON = "AXIOM_ENCODE_QUEUE_PERSON"
ENV_CACHE = "AXIOM_ENCODE_QUEUE_CACHE_DIR"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode queue",
        description="Central encode queue: priorities, atomic claims, outcomes.",
    )
    parser.add_argument(
        "--store-dir",
        default=None,
        help=f"Local directory backend (or ${ENV_DIR}).",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help=f"GitHub backend: OWNER/NAME of the repository (or ${ENV_REPO}).",
    )
    parser.add_argument("--branch", default="encoding-queue-state")
    parser.add_argument("--prefix", default="central-queue")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get(ENV_CACHE),
        help=f"GitHub backend: directory for the blob cache (or ${ENV_CACHE}).",
    )
    commands = parser.add_subparsers(dest="queue_command", required=True)

    def person(sub: argparse.ArgumentParser, required: bool = True) -> None:
        default = os.environ.get(ENV_PERSON)
        sub.add_argument(
            "--person",
            default=default,
            required=required and default is None,
            help=f"Who acts, for example a GitHub login (or ${ENV_PERSON}).",
        )

    add = commands.add_parser("add", help="Add a package to the priority list.")
    add.add_argument("--program", required=True)
    add.add_argument("--jurisdiction", required=True, help="For example us-nc.")
    add.add_argument("--before", help="Package id to go in front of.")
    add.add_argument("--note", default="")
    person(add)

    move = commands.add_parser("move", help="Reorder a package.")
    move.add_argument("package")
    move.add_argument("--before", help="Package id to go in front of; else last.")
    person(move)

    package = commands.add_parser("package", help="Set a package status.")
    package.add_argument("package")
    package.add_argument("--status", required=True, choices=model.PACKAGE_STATUSES)
    package.add_argument("--unblock", default="", help="What unblocks it.")
    person(package)

    policy = commands.add_parser(
        "policy", help="Assign a package to a person; one attempt per unit."
    )
    policy.add_argument("package")
    assign = policy.add_mutually_exclusive_group()
    assign.add_argument(
        "--assigned-to", help="Only this person (a GitHub login) claims its units."
    )
    assign.add_argument("--unassign", action="store_true")
    attempts = policy.add_mutually_exclusive_group()
    attempts.add_argument(
        "--one-attempt",
        dest="one_attempt",
        action="store_const",
        const=True,
        help="Block a unit after its first attempt.",
    )
    attempts.add_argument(
        "--retries",
        dest="one_attempt",
        action="store_const",
        const=False,
        help="The default: three refusals under different encoder versions.",
    )
    person(policy)

    seed = commands.add_parser(
        "seed",
        help="Set the units of one package from a reviewed worklist (CSV with "
        "a citation_path column, in claim order).",
    )
    seed.add_argument("--package", required=True)
    seed.add_argument("--worklist", required=True, type=Path)
    seed.add_argument("--rulespec", required=True, type=Path)
    seed.add_argument("--open-prs", type=Path)
    seed.add_argument("--corpus-ref", default="")
    seed.add_argument("--rulespec-ref")
    person(seed)

    build = commands.add_parser(
        "build", help="Derive the units of the packages from local checkouts."
    )
    build.add_argument("--corpus", required=True, type=Path)
    build.add_argument("--rulespec", required=True, type=Path)
    build.add_argument(
        "--open-prs",
        type=Path,
        help="JSON from `gh pr list --state open --limit 1000 --json "
        "number,files`. Without --limit, gh lists 30 pull requests.",
    )
    build.add_argument("--package", action="append", help="Default: all.")
    build.add_argument("--corpus-ref")
    build.add_argument(
        "--rulespec-ref",
        help="Must name the commit of the --rulespec checkout. The build "
        "always records that commit.",
    )
    person(build)

    listed = commands.add_parser(
        "assigned-citations",
        help="Print every unit citation of the queue's packages (one status "
        "read), for a machine outside the queue to exclude them.",
    )
    listed.add_argument("--format", choices=["lines", "json"], default="lines")
    status = commands.add_parser("status", help="Show the queue.")
    status.add_argument("--json", action="store_true")
    status.add_argument("--encoder-version")

    def owner(sub: argparse.ArgumentParser, required: bool = True) -> None:
        default = os.environ.get(ENV_MACHINE)
        sub.add_argument(
            "--machine",
            default=default,
            required=required and default is None,
            help=f"A label for this machine, not its host name (or ${ENV_MACHINE}).",
        )
        person(sub, required=required)

    claim = commands.add_parser("claim", help="Reserve the next ready units.")
    owner(claim)
    claim.add_argument(
        "--request-id",
        help="Send the same id again after no answer: the same units come "
        "back. Default: a new id, printed as request_id in the answer.",
    )
    claim.add_argument("--count", type=int, default=1)
    claim.add_argument("--package")
    claim.add_argument("--lease-seconds", type=int, default=model.DEFAULT_LEASE_SECONDS)
    claim.add_argument("--encoder-version")
    claim.add_argument(
        "--citation",
        help="A direct claim: reserve this one citation for an encode outside "
        "the packages (for example a direct signed run). Refused unless the "
        "citation, the units above it and the units below it are free.",
    )
    claim.add_argument(
        "--hold-hours",
        type=int,
        help=f"How long a direct claim lasts: {model.MIN_HOLD_HOURS} to "
        f"{model.MAX_HOLD_HOURS} hours (default {model.DEFAULT_HOLD_HOURS}).",
    )

    heartbeat = commands.add_parser("heartbeat", help="Extend leases.")
    heartbeat.add_argument(
        "--lease",
        action="append",
        metavar="CITATION=LEASE_ID",
    )
    heartbeat.add_argument(
        "--claim",
        metavar="CITATION=CLAIM_ID",
        help="Extend a direct claim instead (with --hold-hours, or its own).",
    )
    heartbeat.add_argument("--hold-hours", type=int)
    heartbeat.add_argument(
        "--encoding", action="store_true", help="Mark the units as encoding."
    )
    owner(heartbeat)

    release = commands.add_parser("release", help="Give a unit back.")
    release.add_argument("citation")
    release.add_argument("--lease-id")
    release.add_argument(
        "--claim-id", help="Release a direct claim (its encode never ran)."
    )
    release.add_argument("--category", choices=model.RELEASE_CATEGORIES)
    release.add_argument(
        "--sweep",
        action="store_true",
        help="Free another person's expired direct claim after checking that "
        "no signing run exists for it. The queue owner runs this by "
        "convention; the command binds it to the gh login, and the branch "
        "history records who ran it.",
    )
    release.add_argument("--note", default="")
    owner(release)

    claims = commands.add_parser("direct-claims", help="Open direct claims (owner).")
    claim_commands = claims.add_subparsers(dest="claims_command", required=True)
    init = claim_commands.add_parser(
        "init",
        help="Write the empty list of direct claims and direct_claims: required, the "
        "last rollout step: code older than direct claims refuses the whole "
        "queue from then on. The queue owner runs this by convention; the "
        "command binds it to the gh login (with --repo, --person must be the "
        "login), and the branch history records who ran it.",
    )
    person(init)

    batch = commands.add_parser(
        "apply",
        help="Run a JSON list of claim, heartbeat, report and release "
        "operations in one commit.",
    )
    batch.add_argument("--ops", required=True, help="A JSON file, or - for stdin.")

    report = commands.add_parser("report", help="Record an outcome or a step.")
    report.add_argument("citation")
    report.add_argument(
        "--state",
        choices=[s for s in model.STATES if s not in (model.RESERVED, model.ENCODING)],
    )
    report.add_argument(
        "--claim-id", help="Report the outcome of a direct claim (with --outcome)."
    )
    report.add_argument("--outcome", choices=model.ATTEMPT_OUTCOMES)
    report.add_argument("--lease-id")
    owner(report, required=False)
    report.add_argument("--category")
    report.add_argument("--unblock")
    report.add_argument("--candidate-pr", type=int)
    report.add_argument("--signing-run", type=int)
    report.add_argument("--train-pr", type=int)
    report.add_argument("--note", default="")
    report.add_argument(
        "--reason", help="Why a unit is requeued (--state ready); kept in the ledger."
    )
    report.add_argument(
        "--override-one-attempt",
        action="store_true",
        help="Requeue a unit that got a gate verdict in a one-attempt package; "
        "recorded as an override.",
    )

    holds = commands.add_parser(
        "holds", help="The hold list: units that must not be claimed now."
    )
    hold_commands = holds.add_subparsers(dest="holds_command", required=True)
    publish = hold_commands.add_parser(
        "publish",
        help="Replace the hold list with the rows of local hold files (one "
        "commit; no commit when nothing changed).",
    )
    publish.add_argument(
        "--queue-file",
        action="append",
        default=[],
        metavar="[LABEL=]FILE",
        help="A queue hold file. LABEL defaults to the file name without its "
        "extension.",
    )
    publish.add_argument(
        "--signing-file",
        action="append",
        default=[],
        metavar="[LABEL=]FILE",
        help="A signing hold file.",
    )
    publish.add_argument(
        "--clear",
        action="store_true",
        help="Publish an empty list (with no file): every hold is removed. The "
        "only way to empty the list.",
    )
    publish.add_argument(
        "--drop-source",
        action="append",
        default=[],
        metavar="LABEL",
        help="Remove a source of the published list that this publish has no "
        "file for. Without it, a publish that leaves out a source is refused.",
    )
    publish.add_argument(
        "--repair",
        action="store_true",
        help="Publish over a stored list that fails its check, or is missing "
        "although packages.json says the queue has one, or whose guard file "
        "(lists/holds-guard.json) is damaged. Every such publish "
        "needs it, --clear too. The answer lists the blocked units it freed "
        "(repair_freed). With --clear it also removes the packages.json marker.",
    )
    publish.add_argument(
        "--allow-shrink",
        action="store_true",
        help="Publish even when the holds of a source shrink by more than 20 percent.",
    )
    publish.add_argument(
        "--scope",
        choices=list(model.LIST_SCOPES),
        help="all: keep every row of the files, also the rows outside the "
        "queue, so any party can check any citation (queue check). Such a "
        "list is never stale after a seed or build. Default: only the rows "
        "that apply to units of the queue.",
    )
    person(publish)
    show = hold_commands.add_parser("show", help="Show the published hold list.")
    show.add_argument("--json", action="store_true")

    attempts = commands.add_parser(
        "attempts",
        help="The attempt list: what machine 1 (the owner's local chain) "
        "attempted, and the export of the queue's attempts for machine 1.",
    )
    attempt_commands = attempts.add_subparsers(dest="attempts_command", required=True)
    publish = attempt_commands.add_parser(
        "publish",
        help="Replace the attempt list with the attempts in local runner result "
        "files (results.jsonl); one commit, no commit when nothing changed.",
    )
    publish.add_argument(
        "--results",
        action="extend",
        nargs="+",
        default=[],
        metavar="[LABEL=]FILE",
        help="A results.jsonl of a local runner run. LABEL defaults to the name "
        "of the run folder (the folder of results.jsonl); a default label that "
        "comes from two folders is refused. Files given the same LABEL= are "
        "one source.",
    )
    publish.add_argument(
        "--clear",
        action="store_true",
        help="Publish an empty list (with no file). The only way to empty it.",
    )
    publish.add_argument(
        "--drop-source",
        action="append",
        default=[],
        metavar="LABEL",
        help="Remove a source of the published list that this publish has no "
        "file for. Without it, a publish that leaves out a source is refused. "
        "A drop excuses a lost or less blocking entry only when every source "
        "of the entry is dropped: a drop that loses or lowers an entry that "
        "another source still names also needs --allow-shrink.",
    )
    publish.add_argument(
        "--repair",
        action="store_true",
        help="Publish over a stored list that fails its check, or is missing "
        "although packages.json says the queue has one (attempts: required). "
        "With --clear it also removes the packages.json marker.",
    )
    publish.add_argument(
        "--allow-shrink",
        action="store_true",
        help="Publish even when the list loses a published attempt of a unit "
        "that is still in the queue, or a source shrinks by more than 20 percent.",
    )
    publish.add_argument(
        "--scope",
        choices=list(model.LIST_SCOPES),
        help="all: keep every attempt of the files, also those outside the "
        "queue (see holds publish --scope).",
    )
    person(publish)
    show = attempt_commands.add_parser("show", help="Show the published attempt list.")
    show.add_argument("--json", action="store_true")
    export = attempt_commands.add_parser(
        "export",
        help="Print every unit the queue claimed, attempted or decided, as a "
        "TSV that machine 1's filter reads like a signing hold file. Read only: "
        "with --git-remote it reads the state branch with git fetch.",
    )
    export.add_argument("--format", choices=["tsv"], default="tsv")
    export.add_argument(
        "--git-remote",
        help="The git remote of the queue repository (a URL). The state branch "
        "is fetched with git into --git-cache; no GitHub API call.",
    )
    export.add_argument(
        "--git-cache",
        type=Path,
        help="A folder for the bare repository that the fetch updates. A new "
        "folder is made and marked; an existing folder must be one that this "
        "command made. Default: a temporary folder, removed at the end.",
    )
    export.add_argument("--output", type=Path, help="Write the TSV here, not stdout.")
    export.add_argument(
        "--person",
        help="Who reads the export: a member of a package assigned to this "
        "person is not a row for its assignment, as queue check --person "
        "judges it (default: every member of an assigned package is a row).",
    )
    check = commands.add_parser(
        "check",
        help="Print what keeps one citation from an encode: the holds, the "
        "attempts and the units of the queue on it, above it and below it. "
        "Read only: with --git-remote it reads the state branch with git fetch. "
        "It is a point-in-time read, not a reservation: a party that will "
        "encode makes a direct claim, and exit 0 alone never reserves the unit. "
        f"Exit 0 only when free and complete are both true; exit {CHECK_NOT_FREE} "
        "when either is false (the JSON is printed in both cases); exit 1 when "
        "the check cannot run; exit 2 on a usage error.",
    )
    check.add_argument("--citation", required=True)
    check.add_argument(
        "--person",
        help="Who would encode: a member of a package assigned to another "
        "person is not free (default: every assigned package blocks).",
    )
    check.add_argument(
        "--encoder-version",
        help="Count only the attempts that block this version (default: every "
        "attempt blocks).",
    )
    check.add_argument(
        "--git-remote",
        help="The git remote of the queue repository (a URL); no GitHub API call.",
    )
    check.add_argument(
        "--git-cache",
        type=Path,
        help="A folder for the bare repository that the fetch updates (see "
        "attempts export). Default: a temporary folder, removed at the end.",
    )
    return parser


# ------------------------------------------------------------------ holds

# A corpus hold file: `# rows: N` and other `#` lines, then this header. Each
# row names a corpus row; it holds that row, the units below it and the units
# above it (match "tree").
CORPUS_HOLD_HEADER = ["citation_path", "hold", "class"]
# A signing hold file: leading `#` lines, then a tab-separated header with a
# `unit` column. Each row names one unit (match "unit"). Columns are read by
# name: `unit`, and `class` when there is one (else the source label is the
# class). Other columns (reason, date, release condition) are not published.
UNIT_HOLD_COLUMN = "unit"
UNIT_HOLD_CLASS_COLUMN = "class"


def read_hold_file(path: Path, label: str) -> tuple[str, list[dict[str, str]]]:
    """The match and the rows of one hold file. Any bad line refuses the file.

    Two formats (see the headers above). Only the citation and a short class
    are read; free-text reasons and dates stay on the owner's machine. Rows
    that name the same citation are kept; the publish joins their classes.
    """

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise QueueError(f"hold file {label} cannot be read: {error}") from None
    comments = [line for line in lines if line.startswith("#")]
    body = [line for line in lines if line.strip() and not line.startswith("#")]
    if not body:
        raise QueueError(f"hold file {label} has no header")
    header = [name.strip() for name in body[0].split("\t")]
    rows: list[dict[str, str]] = []
    if header == CORPUS_HOLD_HEADER:
        match = model.HOLD_MATCH_TREE
        counts = [c[len("# rows: ") :] for c in comments if c.startswith("# rows: ")]
        if counts != [str(len(body) - 1)]:
            raise QueueError(
                f"hold file {label}: the `# rows: N` line says {counts}, "
                f"{len(body) - 1} rows were read"
            )
        for number, line in enumerate(body[1:], start=1):
            fields = line.split("\t")
            if len(fields) != 3 or not all(f.strip() for f in fields):
                raise QueueError(f"hold file {label}: bad row {number}")
            rows.append(
                {
                    "citation": fields[0],
                    "class": f"{fields[1].strip()}:{fields[2].strip()}",
                    "source": label,
                }
            )
    elif UNIT_HOLD_COLUMN in header:
        match = model.HOLD_MATCH_UNIT
        if len(set(header)) != len(header):
            raise QueueError(f"hold file {label}: a column name is repeated")
        unit_at = header.index(UNIT_HOLD_COLUMN)
        class_at = (
            header.index(UNIT_HOLD_CLASS_COLUMN)
            if UNIT_HOLD_CLASS_COLUMN in header
            else None
        )
        for number, line in enumerate(body[1:], start=1):
            fields = line.split("\t")
            if len(fields) > len(header):
                raise QueueError(
                    f"hold file {label}: row {number} has {len(fields)} fields, "
                    f"the header {len(header)}"
                )
            fields += [""] * (len(header) - len(fields))
            citation = fields[unit_at].strip()
            hold_class = label if class_at is None else fields[class_at].strip()
            if not citation or not hold_class:
                raise QueueError(f"hold file {label}: bad row {number}")
            rows.append({"citation": citation, "class": hold_class, "source": label})
    else:
        raise QueueError(
            f"hold file {label}: unknown header {header[:5]}; expected "
            f"{CORPUS_HOLD_HEADER} or a header with a {UNIT_HOLD_COLUMN!r} column"
        )
    for number, row in enumerate(rows, start=1):
        try:
            model.check_citation(row["citation"])
            model.check_hold_class(row["class"], "class")
        except QueueError as error:
            raise QueueError(f"hold file {label}: row {number}: {error}") from None
    return match, rows


def _hold_files(args: argparse.Namespace) -> tuple[dict, list[dict[str, str]]]:
    sources: dict[str, dict[str, str]] = {}
    rows: list[dict[str, str]] = []
    given = [(model.HOLD_QUEUE, value) for value in args.queue_file] + [
        (model.HOLD_SIGNING, value) for value in args.signing_file
    ]
    if not given and not args.clear:
        raise QueueError(
            "give a hold file (--queue-file, --signing-file), or --clear to "
            "remove every hold"
        )
    if given and args.clear:
        raise QueueError("--clear publishes an empty list; give no file with it")
    for kind, value in given:
        label, separator, name = value.partition("=")
        if not separator:
            name, label = value, Path(value).name.rsplit(".", 1)[0]
        label = model.check_hold_source(label)
        if label in sources:
            raise QueueError(f"two hold files have the label {label}")
        match, file_rows = read_hold_file(Path(name), label)
        sources[label] = {"kind": kind, "match": match}
        rows += file_rows
    return sources, rows


def _publish_holds(queue: EncodeQueue, args: argparse.Namespace) -> dict[str, Any]:
    sources, rows = _hold_files(args)
    result = queue.publish_holds(
        sources,
        rows,
        person=args.person,
        drop_sources=args.drop_source,
        clear=args.clear,
        allow_shrink=args.allow_shrink,
        repair=args.repair,
        scope=args.scope,
    )
    read = {label: 0 for label in sources}
    for row in rows:
        read[row["source"]] += 1
    for label, count in result["per_source"].items():
        print(
            f"queue: holds of {label}: {count['before']} before, "
            f"{count['after']} after (named by the files"
            + (
                ""
                if count.get("guard", "stored") != "refused"
                else "; the guard could not compare, repair"
            )
            + ")"
            + (
                f" ({result['covered'][label]} left out below a held row of "
                "the same source)"
                if result.get("covered", {}).get(label)
                else ""
            ),
            file=sys.stderr,
        )
    return {**result, "rows_read": read}


def _holds_text(document: dict[str, Any] | None) -> str:
    if document is None:
        return "No hold list is published."
    lines = [
        f"Hold list published at {document['published_at']} by "
        f"{document['published_by']}: {len(document['holds'])} holds "
        + (
            "for every citation (scope all; a row below a held row of its "
            "own source is left out)"
            if document.get("scope") == model.LIST_SCOPE_ALL
            else "on units of the queue"
        )
    ]
    for label, source in sorted(document["sources"].items()):
        count = sum(1 for h in document["holds"] if h["source"] == label)
        lines.append(
            f"  {label}: {source['kind']} holds, match {source['match']}, {count}"
        )
    for hold in document["holds"]:
        kind = document["sources"][hold["source"]]["kind"]
        lines.append(
            f"  {kind:<8} {hold['citation']}  {hold['class']}  ({hold['source']})"
        )
    return "\n".join(lines)


def _with_holds_warning(queue: EncodeQueue, result: dict[str, Any]) -> dict[str, Any]:
    warnings = _holds_warning(queue)
    for warning in warnings:
        print(f"queue: warning: {warning}", file=sys.stderr)
    return {**result, "warnings": [*result.get("warnings", []), *warnings]}


def _holds_warning(queue: EncodeQueue) -> list[str]:
    """After a seed or build: the packages whose claims wait for a publish."""

    try:
        status = queue.status()
    except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
        # The seed or build is committed; only this check failed.
        return [f"the hold list could not be checked: {error}"]
    damaged = (status.get("holds") or {}).get("damaged")
    if damaged:
        return [
            f"the hold list fails its check ({damaged}); no unit is claimed "
            "until you publish it again (queue holds publish)"
        ]
    warnings = []
    stale = [p["id"] for p in status["packages"] if p.get("holds_stale")]
    if stale:
        warnings.append(
            f"the hold list was published for other members of {stale}; their "
            "units are not claimed until you publish it again (queue holds publish)"
        )
    damaged = (status.get("attempts") or {}).get("damaged")
    if damaged:
        return [
            *warnings,
            f"the attempt list of machine 1 fails its check ({damaged}); no unit "
            "is claimed until you publish it again (queue attempts publish)",
        ]
    stale = [p["id"] for p in status["packages"] if p.get("attempts_stale")]
    if stale:
        warnings.append(
            f"the attempt list of machine 1 was published for other members of "
            f"{stale}; their units are not claimed until you publish it again "
            "(queue attempts publish)"
        )
    return warnings


# ---------------------------------------------------------------- attempts

# The outcome of a local runner attempt (``results.jsonl``, schema
# ``axiom-encode-bulk/attempt/v1``) -> the outcome the attempt list publishes.
# An outcome that is not here is published as ``unknown`` (fail closed).
RUNNER_OUTCOMES = {
    "clean_candidate": model.ATTEMPT_CANDIDATE,
    "refused": model.ATTEMPT_REFUSED,
    "deferred_module": model.ATTEMPT_REFUSED,
    "non_computational": model.ATTEMPT_REFUSED,
    "incomplete_output": model.ATTEMPT_REFUSED,
    "already_cited_on_main": model.ATTEMPT_BLOCKED,
    "context_incomplete": model.ATTEMPT_BLOCKED,
    "unknown": model.ATTEMPT_UNKNOWN,
    "timeout": model.ATTEMPT_UNKNOWN,
    "interrupted": model.ATTEMPT_UNKNOWN,
    "infra_error": model.ATTEMPT_UNKNOWN,
    "rate_limited": model.ATTEMPT_UNKNOWN,
}
# Records of results.jsonl that are not attempts: not published.
RUNNER_NOTES = ("review_retry_not_run",)
# The fields of a line of the landed import (landed_attempts.py), and fields
# that only a runner writes: a file under a unit-only label needs the first
# and refuses the second.
LANDED_LINE_FIELDS = ("rulespec_commit", "modules")
RUNNER_LINE_FIELDS = ("runner_version", "citing_modules")


def _runner_time(row: dict[str, Any]) -> str | None:
    for key in ("ended_utc", "started_utc"):
        value = row.get(key)
        if not isinstance(value, str) or not value:
            continue
        try:
            moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if moment.tzinfo is None:
            continue
        return model.format_time(moment)
    return None


def read_results_file(path: Path, label: str) -> tuple[list[dict[str, str]], dict]:
    """The attempts of one local runner ``results.jsonl``. A bad line refuses it.

    Each line is one record of the runner: ``citation``, ``outcome``,
    ``encoder_version`` (missing on a record with no encoder call) and
    ``ended_utc`` / ``started_utc``. Only these are read; paths, findings
    and every other field stay on the owner's machine. Returns the rows and
    counts (``rows``, ``notes`` left out, ``unmapped`` outcomes published as
    ``unknown``).
    """

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise QueueError(f"results file {label} cannot be read: {error}") from None
    rows: list[dict[str, str]] = []
    counts = {"rows": 0, "notes": 0, "unmapped": 0}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            raise QueueError(
                f"results file {label}: line {number} is not JSON (a run that is "
                "still writing? publish again when it ends)"
            ) from None
        if not isinstance(record, dict):
            raise QueueError(f"results file {label}: line {number} is not a record")
        citation, outcome = record.get("citation"), record.get("outcome")
        if not isinstance(citation, str) or not isinstance(outcome, str):
            raise QueueError(
                f"results file {label}: line {number} has no citation or outcome"
            )
        if outcome in RUNNER_NOTES:
            counts["notes"] += 1
            continue
        version = record.get("encoder_version") or ""
        if label in model.ATTEMPT_UNIT_ONLY_SOURCES and (
            outcome != "already_cited_on_main"
            or version
            or not all(key in record for key in LANDED_LINE_FIELDS)
            or any(key in record for key in RUNNER_LINE_FIELDS)
        ):
            # Its attempts block their own unit only: only the landed import
            # of zero-rule modules writes this label (landed_attempts.py
            # --empty-output), never a runner (a runner's skip line also says
            # already_cited_on_main, with its own fields).
            raise QueueError(
                f"results file {label}: line {number} is not a landed citation "
                f"with no version; the label {label} is only for the zero-rule "
                "file of landed_attempts.py (--empty-output)"
            )
        at = _runner_time(record)
        try:
            model.check_citation(citation)
            model.check_attempt_version(version, "encoder_version")
        except QueueError as error:
            raise QueueError(f"results file {label}: line {number}: {error}") from None
        if at is None:
            raise QueueError(
                f"results file {label}: line {number} has no ended_utc or "
                "started_utc time"
            )
        mapped = RUNNER_OUTCOMES.get(outcome)
        if mapped is None:
            counts["unmapped"] += 1
            mapped = model.ATTEMPT_UNKNOWN
        counts["rows"] += 1
        rows.append(
            {
                "citation": citation,
                "encoder_version": version,
                "outcome": mapped,
                "at": at,
                "source": label,
            }
        )
    return rows, counts


def _result_files(args: argparse.Namespace) -> tuple[dict, list[dict[str, str]], dict]:
    if not args.results and not args.clear:
        raise QueueError(
            "give a results file (--results), or --clear to remove every attempt"
        )
    if args.results and args.clear:
        raise QueueError("--clear publishes an empty list; give no file with it")
    sources: dict[str, dict[str, str]] = {}
    rows: list[dict[str, str]] = []
    read: dict[str, dict[str, int]] = {}
    # Where each label came from: the folder (or file) of a default label,
    # or None for a label given with LABEL=. Two folders with one default
    # label (run-r1 of two trials) are two runs, never one source.
    origins: dict[str, Path | None] = {}
    for value in args.results:
        label, separator, name = value.partition("=")
        origin: Path | None = None
        if not separator:
            name = value
            file = Path(value)
            if file.name == "results.jsonl":
                label, origin = file.parent.name, file.parent.resolve()
            else:
                label, origin = file.stem, file.resolve()
        label = model.check_hold_source(label)
        if label in origins and (origin is not None or origins[label] is not None):
            if origin is None or origins[label] is None or origin != origins[label]:
                raise QueueError(
                    f"the label {label} comes from more than one folder; give "
                    "each file its own label (LABEL=FILE), or the same label "
                    "on purpose to merge them"
                )
        origins[label] = origin
        file_rows, counts = read_results_file(Path(name), label)
        sources[label] = {"kind": model.ATTEMPT_KIND_LOCAL}
        rows += file_rows
        total = read.setdefault(
            label, {"files": 0, "rows": 0, "notes": 0, "unmapped": 0}
        )
        total["files"] += 1
        for key, count in counts.items():
            total[key] += count
    return sources, rows, read


def _publish_attempts(queue: EncodeQueue, args: argparse.Namespace) -> dict[str, Any]:
    sources, rows, read = _result_files(args)
    result = queue.publish_attempts(
        sources,
        rows,
        person=args.person,
        drop_sources=args.drop_source,
        clear=args.clear,
        allow_shrink=args.allow_shrink,
        repair=args.repair,
        scope=args.scope,
    )
    changed = {
        label: count
        for label, count in result["per_source"].items()
        if count["before"] != count["after"]
    }
    for label, count in changed.items():
        print(
            f"queue: attempts of {label}: {count['before']} before, "
            f"{count['after']} after",
            file=sys.stderr,
        )
    where = "in all (scope all)" if args.scope else "on units of the queue"
    print(
        f"queue: {result['attempts']} attempts {where} from {len(sources)} sources",
        file=sys.stderr,
    )
    return {**result, "read": read}


def _attempts_text(document: dict[str, Any] | None) -> str:
    if document is None:
        return "No attempt list of machine 1 is published."
    lines = [
        f"Attempt list of machine 1 published at {document['published_at']} by "
        f"{document['published_by']}: {len(document['attempts'])} attempts "
        + (
            "of every row (scope all)"
            if document.get("scope") == model.LIST_SCOPE_ALL
            else "on units of the queue"
        )
        + f", {len(document['sources'])} sources"
    ]
    for entry in document["attempts"]:
        lines.append(
            f"  {entry['outcome']:<9} {entry['citation']}  "
            f"{entry['encoder_version'] or '-'}  {entry['at']}  "
            f"({', '.join(entry['sources'])})"
        )
    return "\n".join(lines)


EXPORT_SCHEMA = "axiom-encode/central-queue/attempts-export/v1"
# The export is a signing hold file: a tab-separated header with a `unit`
# column, `#` comment lines first. Machine 1's filter reads it by column name,
# one unit per row, like its other hold files. `read_hold_file` checks
# `# rows: N` only for the corpus format, not for this one, so machine 1's
# filter must check `# rows: N` itself to refuse a cut file. The `match`
# column says how far a row reaches: `tree` (every row today) blocks the
# unit, every unit above it and every unit below it, as the queue's own tree
# rule does. A filter that matches the `unit` column exactly misses the
# units above and below.
EXPORT_HEADER = ("unit", "class", "reason", "date", "match")


def _tsv_field(value: str) -> str:
    return " ".join(str(value).replace("\t", " ").split())


def export_tsv(export: dict[str, Any]) -> str:
    """The central queue's attempted units as a signing-format hold file."""

    lines = [
        "# The units of the central encode queue that machine 1 must not encode:",
        "# claimed, encoding, candidate, refused, blocked, attempted or assigned there.",
        f"# schema: {EXPORT_SCHEMA}",
        f"# revision: {export['revision']}",
        f"# at: {export['at']}",
        f"# rows: {len(export['units'])}",
        "# match: tree rows block the unit, every unit above it and every "
        "unit below it",
        "\t".join(EXPORT_HEADER),
    ]
    for row in export["units"]:
        state = row["state"].replace("_", "-")
        reason = f"{row['state']} in the central queue, package {row['package']}"
        reason += f"; attempts {row['attempts']}"
        if row["versions"]:
            reason += "; versions " + ",".join(row["versions"])
        if row["category"]:
            reason += f"; category {row['category']}"
        if row["candidate_pr"]:
            reason += f"; candidate pull request {row['candidate_pr']}"
        if row.get("assigned_to"):
            reason += f"; assigned to {row['assigned_to']}"
        lines.append(
            "\t".join(
                _tsv_field(x)
                for x in (
                    row["citation"],
                    f"central-{state}",
                    reason,
                    row["updated_at"],
                    row.get("match", model.EXPORT_MATCH_TREE),
                )
            )
        )
    return "\n".join(lines) + "\n"


def _export_store(
    args: argparse.Namespace, temporary: Path | None, command: str = "attempts export"
) -> QueueStore:
    """The read-only store of the export: only what its command line names.

    ``$AXIOM_ENCODE_QUEUE_DIR`` and ``$AXIOM_ENCODE_QUEUE_REPO`` are never
    read here (:func:`_backend_defaults`).
    """

    if args.repo:
        raise QueueError(
            f"{command} reads with git fetch, never the GitHub API: give "
            "--git-remote (or --store-dir), not --repo"
        )
    if args.git_remote:
        if args.store_dir:
            raise QueueError("give --git-remote or --store-dir, not both")
        cache = args.git_cache
        if cache is None:
            # A new folder inside the temporary one: the reader makes and
            # marks it, and refuses a folder that it did not make.
            cache = temporary / "git"
        return GitFetchStore(
            args.git_remote, branch=args.branch, prefix=args.prefix, cache_dir=cache
        )
    if not args.store_dir:
        raise QueueError(
            f"{command} reads only the backend on its command line: give "
            f"--git-remote or --store-dir (${ENV_DIR} and ${ENV_REPO} are not read)"
        )
    if args.git_cache is not None:
        raise QueueError("--git-cache needs --git-remote")
    # A mistyped folder is refused before the store opens it: the local
    # store makes its folder and lock file on the first read.
    root = Path(args.store_dir)
    if not (root / model.PACKAGES_DOC).is_file():
        raise QueueError(
            f"--store-dir {root} is not a queue store (no {model.PACKAGES_DOC})"
        )
    return ReadOnlyStore(LocalFileStore(root))


def _export(args: argparse.Namespace) -> str | dict[str, Any]:
    temporary = None
    if args.git_remote and args.git_cache is None:
        temporary = Path(tempfile.mkdtemp(prefix="axiom-queue-export-"))
    try:
        queue = EncodeQueue(_export_store(args, temporary))
        export = queue.central_attempts(person=args.person)
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
    text = export_tsv(export)
    if args.output is None:
        return text.rstrip("\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    LocalFileStore._write_atomic(args.output, text)
    return {
        "written": str(args.output),
        "rows": len(export["units"]),
        "revision": export["revision"],
    }


def _check(args: argparse.Namespace) -> dict[str, Any]:
    temporary = None
    if args.git_remote and args.git_cache is None:
        temporary = Path(tempfile.mkdtemp(prefix="axiom-queue-check-"))
    try:
        queue = EncodeQueue(_export_store(args, temporary, "queue check"))
        return queue.check(
            args.citation, encoder_version=args.encoder_version, person=args.person
        )
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)


def _gh_login() -> str | None:
    result = subprocess.run(
        ["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True
    )
    return (result.stdout.strip() or None) if result.returncode == 0 else None


def _store(args: argparse.Namespace) -> QueueStore:
    if bool(args.store_dir) == bool(args.repo):
        raise QueueError(
            f"choose one backend: --store-dir (or ${ENV_DIR}) or --repo (or ${ENV_REPO})"
        )
    if args.store_dir:
        return LocalFileStore(Path(args.store_dir))
    return GitHubBranchStore(
        args.repo, branch=args.branch, prefix=args.prefix, cache_dir=args.cache_dir
    )


def _git_head(checkout: Path) -> str:
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _git(checkout: Path, *argv: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(checkout), *argv],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _rulespec_commit(checkout: Path, label: str | None) -> str:
    """The commit of the RuleSpec checkout; the build order check needs it.

    ``label`` (``--rulespec-ref``) cannot replace it: a wrong label would
    defeat the check. It must name the same commit.
    """

    head = _git(checkout, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    commit = head.stdout.strip() if head is not None and head.returncode == 0 else ""
    top = _git(checkout, "rev-parse", "--show-toplevel")
    root = top.stdout.strip() if top is not None and top.returncode == 0 else ""
    if len(commit) < 40 or not root or Path(root).resolve() != checkout.resolve():
        raise QueueError(
            "--rulespec is not a git checkout with a commit (give the root of "
            "the checkout); the build cannot tell if it is behind the previous "
            "build"
        )
    # The build reads the files of the working tree, so they must be the
    # files of the commit it records.
    # An untracked file counts: a module that is not on main would hide a unit.
    changed = _git(checkout, "status", "--porcelain")
    if changed is None or changed.returncode != 0 or changed.stdout.strip():
        raise QueueError(
            "--rulespec has changed files or untracked files that are not "
            "committed; the build reads the working tree and records the "
            "commit, so they must agree"
        )
    if label:
        if label.startswith("-"):
            raise QueueError("--rulespec-ref is not a commit")
        named = _git(
            checkout, "rev-parse", "--verify", "--quiet", "--end-of-options",
            f"{label}^{{commit}}",
        )  # fmt: skip
        if named is None or named.returncode != 0 or named.stdout.strip() != commit:
            raise QueueError(
                f"--rulespec-ref {label} is not the commit of the checkout ({commit})"
            )
    return commit


def _ancestry(checkout: Path):
    """``ancestry(previous, new)`` for :meth:`EncodeQueue.apply_build`."""

    def decide(previous: str, new: str) -> bool | None:
        if previous.startswith("-") or new.startswith("-"):
            return None
        for commit in (previous, new):
            known = _git(
                checkout, "cat-file", "-e", "--end-of-options", f"{commit}^{{commit}}"
            )
            if known is None or known.returncode != 0:
                return None
        result = _git(
            checkout, "merge-base", "--is-ancestor", "--end-of-options", previous, new
        )
        if result is None or result.returncode not in (0, 1):
            return None
        shallow = _git(checkout, "rev-parse", "--is-shallow-repository")
        if result.returncode == 1 and (
            shallow is None or shallow.stdout.strip() != "false"
        ):
            return None  # a shallow clone cannot prove "not a descendant"
        return result.returncode == 0

    return decide


# The default page size of `gh pr list`. A list of exactly this length was
# very likely cut, and the build then misses open candidates.
GH_PR_LIST_DEFAULT_LIMIT = 30


def _encoder_version(explicit: str | None) -> str:
    if explicit:
        return explicit
    from axiom_encode import __version__

    return __version__


def _build(queue: EncodeQueue, args: argparse.Namespace) -> dict[str, Any]:
    for label, path in (("corpus", args.corpus), ("rulespec", args.rulespec)):
        if not path.is_dir():
            raise QueueError(f"--{label} is not a directory")
    status = queue.status()
    # A seeded package keeps its worklist: a build derives it only when it is
    # named with --package.
    packages = [
        p
        for p in status["packages"]
        if (p["id"] in (args.package or []))
        or (not args.package and not (p.get("inputs") or {}).get("worklist_sha256"))
    ]
    missing = sorted(set(args.package or []) - {p["id"] for p in packages})
    if missing:
        raise QueueError(f"packages are not in the queue: {missing}")
    if not packages:
        raise QueueError("the queue has no package; add one first")
    rulespec_commit = _rulespec_commit(args.rulespec, args.rulespec_ref)
    open_prs: dict[str, int] = {}
    warnings: list[str] = []
    if args.open_prs:
        listed = _read_json(args.open_prs)
        if not isinstance(listed, list):
            raise QueueError("--open-prs is not a JSON list")
        open_prs = queue_build.open_pr_paths(listed)
        if len(listed) == GH_PR_LIST_DEFAULT_LIMIT:
            warnings.append(
                f"--open-prs lists exactly {GH_PR_LIST_DEFAULT_LIMIT} pull "
                "requests, the default limit of `gh pr list`: the list may be "
                "cut, and a unit with an open candidate then shows as ready. "
                "List again with --limit 1000."
            )
    else:
        warnings.append(
            "built with no open pull request list (--open-prs): a unit with "
            "an open candidate pull request shows as ready"
        )
    bundles = {
        program: queue_build.load_bundle(args.corpus, program)
        for program in sorted({p["program"] for p in packages})
    }
    jurisdictions: set[str] = set()
    for entry in packages:
        for document in queue_build.in_scope_documents(
            bundles[entry["program"]], entry["jurisdiction"]
        ):
            root = document.get("citation_path") or ""
            if root:
                jurisdictions.add(root.split("/")[0])
    index = queue_build.index_corpus(args.corpus, jurisdictions)
    modules, cited, empty = queue_build.scan_rulespec_landed(args.rulespec)
    inputs = {
        "corpus_ref": args.corpus_ref or _git_head(args.corpus),
        "rulespec_ref": rulespec_commit,
        "open_prs_listed": bool(args.open_prs),
    }
    now = datetime.fromisoformat(status["at"].replace("Z", "+00:00"))
    built = {
        entry["id"]: queue_build.derive_package(
            entry["program"],
            entry["jurisdiction"],
            bundle=bundles[entry["program"]],
            corpus_index=index,
            main_modules=modules,
            main_cited=cited,
            main_empty=empty,
            open_prs=open_prs,
            now=now,
            inputs={
                **inputs,
                "bundle_as_of": str(bundles[entry["program"]].get("as_of", "")),
            },
        )
        for entry in packages
    }
    result = queue.apply_build(
        built, person=args.person, ancestry=_ancestry(args.rulespec)
    )
    for warning in warnings:
        print(f"queue: warning: {warning}", file=sys.stderr)
    return {**result, "warnings": warnings}


def _open_prs(path: Path | None) -> tuple[dict[str, int], list[str]]:
    if path is None:
        return {}, [
            "no open pull request list (--open-prs): a unit with an open "
            "candidate pull request shows as ready"
        ]
    listed = _read_json(path)
    if not isinstance(listed, list):
        raise QueueError("--open-prs is not a JSON list")
    warnings = []
    if len(listed) == GH_PR_LIST_DEFAULT_LIMIT:
        warnings.append(
            f"--open-prs lists exactly {GH_PR_LIST_DEFAULT_LIMIT} pull requests; "
            "the list may be cut. List again with --limit 1000."
        )
    return queue_build.open_pr_paths(listed), warnings


def seed_document(
    package: str,
    rows: list[dict[str, str]],
    *,
    worklist_sha256: str,
    main_modules: set[str],
    main_cited: set[str],
    open_prs: dict[str, int],
    now: datetime,
    inputs: dict[str, Any],
    main_empty: AbstractSet[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """The units document of a seeded package, and what the seed left out.

    The worklist order is the claim order. A row is left out when its
    citation is not a valid unit citation, repeats, or is on RuleSpec main
    (the target file exists, or a module cites it, or a module with rules
    cites a parent or a part; ``main_empty`` names the cited paths that only
    modules with zero rules name). A row with an open pull request for its
    target stays, as a candidate.
    """

    sorted_cited = sorted(main_cited)
    units: list[dict[str, Any]] = []
    left_out: dict[str, list[str]] = {"invalid": [], "repeated": [], "on_main": []}
    seen: set[str] = set()
    for row in rows:
        citation = (row.get("citation_path") or "").strip()
        try:
            model.check_citation(citation)
            target = model.target_path(citation)
        except QueueError:
            left_out["invalid"].append(citation)
            continue
        if citation in seen:
            left_out["repeated"].append(citation)
            continue
        seen.add(citation)
        if target in main_modules or queue_build._on_main(
            citation, main_cited, sorted_cited, main_empty
        ):
            left_out["on_main"].append(citation)
            continue
        unit: dict[str, Any] = {"citation": citation, "rank": len(units) + 1}
        heading = queue_build._plain(row.get("heading"))
        if heading:
            unit["heading"] = heading
        part = queue_build._plain(row.get("bundle_part"))
        if part:
            unit["part"] = part
        chars = (row.get("source_chars") or "").strip()
        if chars.isdigit():
            unit["source_chars"] = int(chars)
        if target in open_prs:
            unit["open_pr"] = open_prs[target]
        units.append(unit)
    document = {
        "schema": model.UNITS_SCHEMA,
        "package": package,
        "built_at": model.format_time(now),
        "inputs": {**inputs, "worklist_sha256": worklist_sha256},
        "on_main": len(left_out["on_main"]),
        "units": units,
    }
    return document, left_out


def _seed(queue: EncodeQueue, args: argparse.Namespace) -> dict[str, Any]:
    if not args.rulespec.is_dir():
        raise QueueError("--rulespec is not a directory")
    try:
        raw = args.worklist.read_bytes()
    except OSError as error:
        raise QueueError(f"--worklist cannot be read: {error}") from None
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    if not rows or "citation_path" not in rows[0]:
        raise QueueError("--worklist has no citation_path column")
    status = queue.status()
    if args.package not in {p["id"] for p in status["packages"]}:
        raise QueueError(f"package {args.package} is not in the queue; add it first")
    rulespec_commit = _rulespec_commit(args.rulespec, args.rulespec_ref)
    open_prs, warnings = _open_prs(args.open_prs)
    modules, cited, empty = queue_build.scan_rulespec_landed(args.rulespec)
    now = datetime.fromisoformat(status["at"].replace("Z", "+00:00"))
    document, left_out = seed_document(
        args.package,
        rows,
        worklist_sha256=hashlib.sha256(raw).hexdigest(),
        main_modules=modules,
        main_cited=cited,
        main_empty=empty,
        open_prs=open_prs,
        now=now,
        inputs={
            "corpus_ref": args.corpus_ref,
            "rulespec_ref": rulespec_commit,
            "open_prs_listed": bool(args.open_prs),
        },
    )
    result = queue.apply_build(
        {args.package: document},
        person=args.person,
        ancestry=_ancestry(args.rulespec),
        keep_attempted=True,
    )
    for warning in warnings:
        print(f"queue: warning: {warning}", file=sys.stderr)
    return {**result, "left_out": left_out, "warnings": warnings}


def _status_text(status: dict[str, Any]) -> str:
    lines = [f"Central encode queue at {status['at']} (revision {status['revision']})"]
    holds = status.get("holds")
    if holds and holds.get("damaged"):
        lines.append(f"Hold list: DAMAGED, no unit is claimed ({holds['damaged']})")
    elif holds:
        lines.append(
            f"Hold list: {holds['count']} holds, published {holds['published_at']} "
            f"by {holds['published_by']} (queue holds show)"
        )
    attempts = status.get("attempts")
    if attempts and attempts.get("damaged"):
        lines.append(
            "Attempt list of machine 1: DAMAGED, no unit is claimed "
            f"({attempts['damaged']})"
        )
    elif attempts:
        lines.append(
            f"Attempt list of machine 1: {attempts['count']} attempts, published "
            f"{attempts['published_at']} by {attempts['published_by']} "
            "(queue attempts show)"
        )
    claims = status.get("direct_claims")
    if claims and claims.get("damaged"):
        lines.append(
            f"Direct claims: DAMAGED, no unit is claimed ({claims['damaged']})"
        )
    elif claims:
        lines.append(
            f"Direct claims: {claims['count']} in all, {len(claims['open'])} open"
        )
        for claim in claims["open"]:
            lines.append(
                f"  {claim['effective']:<9} {claim['owner']['machine']}/"
                f"{claim['owner']['person']}  {claim['citation']}  "
                f"(until {claim['expires_at']}, {claim['claim_id']})"
            )
    lines.append("")
    lines.append("Encoding now:")
    if not status["active"]:
        lines.append("  nothing")
    for row in status["active"]:
        owner = row["owner"]
        lines.append(
            f"  {row['state']:<9} {owner['machine']}/{owner['person']}  "
            f"{row['citation']}  (lease to {row['lease_expires_at']})"
        )
    lines.append("")
    header = (
        f"{'#':>3} {'package':<22} {'status':<8} "
        + " ".join(f"{s[:8]:>8}" for s in model.STATES)
        + f" {'on main':>8}"
    )
    lines.append(header)
    for package in status["packages"]:
        counts = package["counts"]
        lines.append(
            f"{package['rank']:>3} {package['id']:<22} {package['status']:<8} "
            + " ".join(f"{counts[s]:>8}" for s in model.STATES)
            + f" {package['landed_on_main']:>8}"
        )
        if not package["built"]:
            lines.append("      not built yet: run `axiom-encode queue build`")
        elif package["unblock"]:
            lines.append(f"      blocked: {package['unblock']}")
        if package["built"] and not (package["inputs"] or {}).get("open_prs_listed"):
            lines.append(
                "      built with no open pull request list: open candidates "
                "show as ready"
            )
    return "\n".join(lines)


def _read_json(source: Path | str) -> Any:
    try:
        text = sys.stdin.read() if str(source) == "-" else Path(source).read_text()
        return json.loads(text)
    except (OSError, ValueError) as error:
        raise QueueError(f"cannot read JSON from {source}: {error}") from None


def _parse_leases(values: list[str]) -> dict[str, str]:
    leases = {}
    for value in values:
        citation, separator, lease_id = value.rpartition("=")
        if not separator or not citation or not lease_id:
            raise QueueError("--lease must be CITATION=LEASE_ID")
        leases[citation] = lease_id
    return leases


def _run(args: argparse.Namespace) -> Any:
    if args.queue_command == "attempts" and args.attempts_command == "export":
        return _export(args)
    if args.queue_command == "check":
        return _check(args)
    queue = EncodeQueue(_store(args))
    command = args.queue_command
    if command == "add":
        return queue.add_package(
            args.program,
            args.jurisdiction,
            person=args.person,
            before=args.before,
            note=args.note,
        )
    if command == "move":
        return {
            "order": queue.move_package(
                args.package, person=args.person, before=args.before
            )
        }
    if command == "package":
        return queue.set_package_status(
            args.package, args.status, person=args.person, unblock=args.unblock
        )
    if command == "policy":
        return queue.set_package_policy(
            args.package,
            person=args.person,
            assigned_to=args.assigned_to,
            unassign=args.unassign,
            one_attempt=args.one_attempt,
        )
    if command == "seed":
        return _with_holds_warning(queue, _seed(queue, args))
    if command == "build":
        return _with_holds_warning(queue, _build(queue, args))
    if command == "holds":
        if args.holds_command == "publish":
            return _publish_holds(queue, args)
        document = queue.hold_list()
        if args.json:
            return {"holds": document}
        return _holds_text(document)
    if command == "attempts":
        if args.attempts_command == "publish":
            return _publish_attempts(queue, args)
        document = queue.attempt_list()
        if args.json:
            return {"attempts": document}
        return _attempts_text(document)
    if command == "assigned-citations":
        citations = sorted(
            {
                row["citation"]
                for package in queue.status()["packages"]
                for row in package["units"]
            }
        )
        if args.format == "json":
            return {"citations": citations}
        return "\n".join(citations)
    if command == "status":
        status = queue.status(encoder_version=args.encoder_version)
        return status if args.json else _status_text(status)
    if command == "claim" and args.citation:
        return _direct_claim(queue, args)
    if command == "claim":
        if args.hold_hours is not None:
            raise QueueError("--hold-hours goes with --citation (a direct claim)")
        # One id for this claim, made before the first attempt and printed,
        # so the caller can send the same claim again after no answer.
        request_id = args.request_id or uuid.uuid4().hex
        try:
            claimed = queue.claim(
                machine=args.machine,
                person=args.person,
                encoder_version=_encoder_version(args.encoder_version),
                count=args.count,
                package=args.package,
                lease_seconds=args.lease_seconds,
                request_id=request_id,
            )
        except GitHubUnknownResult as error:
            if args.request_id:
                raise
            # The claim may have been written. The caller needs the id.
            raise QueueError(
                f"{error}. The claim may be applied: send it again with "
                f"--request-id {request_id}"
            ) from None
        return {"claimed": claimed, "request_id": request_id}
    if command == "heartbeat" and args.claim:
        if args.lease:
            raise QueueError("give --lease or --claim, not both")
        citation, claim_id = _parse_leases([args.claim]).popitem()
        return queue.heartbeat_citation(
            citation,
            claim_id,
            machine=args.machine,
            person=args.person,
            hold_hours=args.hold_hours,
        )
    if command == "heartbeat":
        if not args.lease or args.hold_hours is not None:
            raise QueueError("heartbeat needs --lease, or --claim with --hold-hours")
        return {
            "leases": queue.heartbeat(
                _parse_leases(args.lease),
                machine=args.machine,
                person=args.person,
                encoding=args.encoding,
            )
        }
    if command == "direct-claims":
        _require_login(args, "direct-claims init")
        return queue.init_claims(person=args.person)
    if command == "release" and args.claim_id:
        if args.sweep:
            _require_login(args, "a sweep")
        if args.lease_id:
            raise QueueError("give --lease-id or --claim-id, not both")
        if not args.category:
            raise QueueError(
                "a direct release needs --category "
                + "|".join(model.RELEASE_CATEGORIES)
            )
        return queue.release_citation(
            args.citation,
            args.claim_id,
            machine=args.machine,
            person=args.person,
            category=args.category,
            sweep=args.sweep,
            note=args.note,
        )
    if command == "release":
        if not args.lease_id or args.category or args.sweep:
            raise QueueError("release needs --lease-id, or --claim-id with --category")
        return queue.release(
            args.citation, args.lease_id, machine=args.machine, person=args.person
        )
    if command == "apply":
        return {"results": queue.apply(_read_json(args.ops))}
    if command == "report" and args.claim_id:
        if args.state or args.lease_id or not args.outcome:
            raise QueueError(
                "a direct report needs --claim-id and --outcome, not --state "
                "or --lease-id"
            )
        if not args.machine:
            raise QueueError("a direct report needs --machine")
        return queue.report_citation(
            args.citation,
            args.claim_id,
            machine=args.machine,
            person=args.person,
            outcome=args.outcome,
            signing_run=args.signing_run,
            candidate_pr=args.candidate_pr,
            note=args.note,
        )
    if command == "report":
        if not args.state or args.outcome:
            raise QueueError("report needs --state, or --claim-id with --outcome")
        if args.state == model.READY and not args.lease_id and args.repo:
            # A requeue acts as the gh login, not as a typed label.
            login = _gh_login()
            if login != args.person:
                raise QueueError(
                    f"--person {args.person} is not the gh login {login!r}; a "
                    "requeue acts as the gh login"
                )
        return queue.report(
            args.citation,
            args.state,
            lease_id=args.lease_id,
            machine=args.machine if args.lease_id else None,
            person=args.person,
            category=args.category,
            unblock=args.unblock,
            candidate_pr=args.candidate_pr,
            signing_run=args.signing_run,
            train_pr=args.train_pr,
            note=args.note,
            reason=args.reason,
            override_one_attempt=args.override_one_attempt,
        )
    raise QueueError(f"unknown queue command {command!r}")


def _require_login(args: argparse.Namespace, what: str) -> None:
    """With the GitHub backend, ``--person`` must be the gh login: an owner
    step acts as the login, not as a typed label (as a requeue does)."""

    if not args.repo:
        return
    login = _gh_login()
    if login != args.person:
        raise QueueError(
            f"--person {args.person} is not the gh login {login!r}; {what} acts "
            "as the gh login"
        )


def _direct_claim(queue: EncodeQueue, args: argparse.Namespace) -> dict[str, Any]:
    if args.package or args.count != 1:
        raise QueueError("a direct claim (--citation) takes no --package or --count")
    if args.lease_seconds != model.DEFAULT_LEASE_SECONDS:
        raise QueueError("a direct claim lasts --hold-hours, not --lease-seconds")
    request_id = args.request_id or uuid.uuid4().hex
    try:
        return queue.claim_citation(
            args.citation,
            machine=args.machine,
            person=args.person,
            encoder_version=_encoder_version(args.encoder_version),
            hold_hours=(
                model.DEFAULT_HOLD_HOURS if args.hold_hours is None else args.hold_hours
            ),
            request_id=request_id,
        )
    except GitHubUnknownResult as error:
        if args.request_id:
            raise
        raise QueueError(
            f"{error}. The claim may be applied: send it again with "
            f"--request-id {request_id}"
        ) from None


def _is_export(args: argparse.Namespace) -> bool:
    """The read-only commands that read only the backend on their command line."""

    return args.queue_command == "check" or (
        args.queue_command == "attempts"
        and getattr(args, "attempts_command", None) == "export"
    )


def _backend_defaults(args: argparse.Namespace) -> None:
    """Fill --store-dir and --repo from the environment, except for the export.

    The export reads only the backend named on its command line: a default
    from the environment could point it at the GitHub API (``--repo``) or at
    another store than the one the owner meant.
    """

    if _is_export(args):
        return
    if args.store_dir is None:
        args.store_dir = os.environ.get(ENV_DIR) or None
    if args.repo is None:
        args.repo = os.environ.get(ENV_REPO) or None


# ``queue check`` printed its answer, and the citation is not free or the
# lists do not cover it (``complete`` false). Not 1: the check did run.
CHECK_NOT_FREE = 3


def run_queue(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    _backend_defaults(args)
    try:
        result = _run(args)
    except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
        print(f"queue: refused: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - one line, never a traceback
        print(
            f"queue: refused: unexpected {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1
    if isinstance(result, str):
        print(result)
    else:
        print(json.dumps(result, indent=1, sort_keys=True))
    if args.queue_command == "check" and not (result["free"] and result["complete"]):
        return CHECK_NOT_FREE
    return 0
