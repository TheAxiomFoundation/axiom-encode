"""The plan of one pass of the automatic promotion dispatcher.

The dispatcher is not trusted. It starts at most one signing run for a
candidate that the gate would admit now; the signing run reads every fact
again and decides with the same gate (``reviewed_pr_admission``, basis
``harness``). A wrong dispatch costs one refused run, with one exception: the
gate has no fact for a signing run that has not opened its pull request. A
dispatch beside such a run can cost a signature that is stale at landing.

This module holds what one pass decides, with no network call of its own:
which pull requests it inspects, the one unit of a candidate, the count of
earlier automatic runs, and the inputs of the dispatch. ``run_pass`` puts
them in order around three callables that the caller supplies: ``fetch`` (a
read of the GitHub API), ``query`` (one GraphQL read) and ``dispatch`` (the
start of the signing workflow). ``scripts/auto_promotion_dispatcher.py``
supplies all three.

A pass dispatches only the next unit to land. A manifest binds the corpus
release, so a signature that waits behind another landing or behind a new
pin can become stale. While a signing run for the country is unfinished, a
signed unit has not landed or a ready pull request changes the corpus pin,
the pass starts nothing.

SWITCHED OFF. ``run_pass`` reads nothing and dispatches nothing unless
``DISPATCHER_ENABLED``, ``auto_promotion_gate.AUTO_PROMOTION_ENABLED`` and
``reviewed_pr_admission.HARNESS_ADMISSION_ENABLED`` are each exactly
``True``. Each is a constant on encoder main: no environment variable,
dispatch input or setting turns one. See
docs/automatic-promotion-signing.md.
"""

from __future__ import annotations

import base64
import json
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from axiom_encode import (
    auto_promotion_admission,
    auto_promotion_facts,
    auto_promotion_gate,
    candidate_review_record,
    reviewed_pr_admission,
)

# The switch of the dispatcher itself. A reviewed change of this line turns
# it; the switches of the gate and of the admission stay their own.
DISPATCHER_ENABLED: Final[bool] = False

# One pass asks the gate about at most this many candidates, oldest first,
# and starts at most one run: the admission requires the current ``main``
# head, and a landing moves it. A pull request that a cheap check skips does
# not count, so those cannot hold the lane: not on the current ``main`` head
# (every other candidate after a landing), not one new unit, no trusted
# status or one that is not ``success``, an earlier automatic run, or a run
# list that was not read. Pull requests off the ``main`` head cost no read
# and are left out before any bound; of those on it the pass looks at no
# more than ``MAX_SCANNED``.
MAX_INSPECTED: Final = 5
MAX_SCANNED: Final = 30
# Pages of the list of open pull requests that one pass reads.
MAX_PULL_PAGES: Final = 5
# Pages of the run list that one candidate may cost.
MAX_RUN_PAGES: Final = 5
# Every status of a run that has not ended.
UNFINISHED: Final = ("waiting", "pending", "requested", "queued", "in_progress")
ENCODER_REPOSITORY: Final = "TheAxiomFoundation/axiom-encode"
SIGNING_WORKFLOW: Final = "targeted-signed-reencode.yml"
TOOLCHAIN_PATH: Final = ".axiom/workflow-toolchain.toml"
PER_PAGE: Final = 100

_SHA1 = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"TheAxiomFoundation/rulespec-([a-z]{2})")
# The country of the citation that ends the name of a signing run.
_RUN_COUNTRY = re.compile(r"[^\]]*\] ([a-z]{2})(?:-[a-z0-9-]+)?/.*")
_BRANCH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,254}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_MODULE_SUFFIX: Final = ".yaml"
_COMPANION_SUFFIX: Final = ".test.yaml"

Fetch = Callable[[str], object]


@dataclass(frozen=True)
class Candidate:
    number: int
    head: str
    branch: str
    body: object


@dataclass(frozen=True)
class Outcome:
    """What one pass did: the inputs of the one dispatch, or none."""

    dispatched: dict[str, str] | None
    # One line for each inspected candidate, and for a pass that stopped.
    notes: tuple[str, ...]


def enabled() -> bool:
    """Every switch is exactly ``True``."""
    return (
        DISPATCHER_ENABLED is True
        and auto_promotion_gate.AUTO_PROMOTION_ENABLED is True
        and reviewed_pr_admission.HARNESS_ADMISSION_ENABLED is True
    )


def _field(value: object, *names: str) -> object:
    for name in names:
        if type(value) is not dict:
            return None
        value = value.get(name)
    return value


def candidates(
    pulls: object, repository: str, main_head: object
) -> tuple[Candidate, ...]:
    """The pull requests that one pass inspects, oldest first.

    Open, not a draft, into ``main`` at its current head ``main_head``, with
    head and base in ``repository``. This only saves reads: the gate judges
    each of these facts again.
    """
    if (
        type(pulls) is not list
        or type(main_head) is not str
        or not _SHA1.fullmatch(main_head)
    ):
        return ()
    found: list[Candidate] = []
    for pull in pulls:
        number = _field(pull, "number")
        head = _field(pull, "head", "sha")
        branch = _field(pull, "head", "ref")
        if (
            type(number) is not int
            or number <= 0
            or type(head) is not str
            or not _SHA1.fullmatch(head)
            or type(branch) is not str
            or not _BRANCH.fullmatch(branch)
            or ".." in branch
            or _field(pull, "state") != "open"
            or _field(pull, "draft") is not False
            or _field(pull, "base", "ref") != "main"
            or _field(pull, "base", "sha") != main_head
            or _field(pull, "base", "repo", "full_name") != repository
            or _field(pull, "head", "repo", "full_name") != repository
        ):
            continue
        found.append(Candidate(number, head, branch, _field(pull, "body")))
    found.sort(key=lambda candidate: candidate.number)
    return tuple(found[:MAX_SCANNED])


def single_unit(files: object, body: object) -> tuple[str, str] | None:
    """The (citation, module path) of a candidate of exactly one unit.

    The changed files are one new module and its new companion, and the body
    holds exactly one review record, for that module. The automatic lane
    holds one unit (``reviewed_pr_admission.HARNESS_MAX_UNITS``).
    """
    if type(files) is not list or len(files) != 2:
        return None
    names = []
    for item in files:
        name = _field(item, "filename")
        if type(name) is not str or _field(item, "status") != "added":
            return None
        names.append(name)
    modules = [name for name in names if not name.endswith(_COMPANION_SUFFIX)]
    if len(modules) != 1 or not modules[0].endswith(_MODULE_SUFFIX):
        return None
    module = modules[0]
    companion = module[: -len(_MODULE_SUFFIX)] + _COMPANION_SUFFIX
    if sorted(names) != sorted((module, companion)):
        return None
    try:
        records = candidate_review_record.extract_records(body)
    except Exception:  # noqa: BLE001 - a body that cannot be read has no record
        return None
    if len(records) != 1 or _field(records[0], "rulespec_path") != module:
        return None
    citation = _field(records[0], "citation")
    if type(citation) is not str or not citation:
        return None
    return citation, module


def toolchain_pins(content: object) -> tuple[str, str] | None:
    """The corpus and rules engine commits that the candidate head pins."""
    if type(content) is not bytes:
        return None
    try:
        table = tomllib.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    corpus = _field(table, "workflow_toolchain", "axiom_corpus_ref")
    engine = _field(table, "workflow_toolchain", "axiom_rules_engine_ref")
    if (
        type(corpus) is not str
        or not _SHA1.fullmatch(corpus)
        or type(engine) is not str
        or not _SHA1.fullmatch(engine)
    ):
        return None
    return corpus, engine


def first_trusted_status_time(entries: object) -> str | None:
    """When the first status of an enrolled publisher was put on the head.

    ``entries`` is one complete page of the status list of the head. GitHub
    sets the time. Only a head with exactly one such status, a ``success``,
    has a time. The pass skips every other head: the gate would refuse it
    for as long as the head stands.
    """
    if type(entries) is not list or len(entries) >= PER_PAGE:
        return None
    publishers = auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS
    trusted = []
    for entry in entries:
        creator = _field(entry, "creator", "id")
        if (
            _field(entry, "context") == auto_promotion_gate.REVIEW_STATUS_CONTEXT
            and type(creator) is int
            and creator in publishers
            and _field(entry, "creator", "login") == publishers[creator]
            and _field(entry, "creator", "type") == "User"
        ):
            trusted.append(entry)
    if len(trusted) != 1 or _field(trusted[0], "state") != "success":
        return None
    created = _field(trusted[0], "created_at")
    if type(created) is not str or not _TIME.fullmatch(created):
        return None
    return created


def read_runs(fetch: Fetch, since: str) -> list | None:
    """Every signing run that the Actions bot started at or after ``since``.

    The queue dispatcher starts signing runs as the bot too, so the list
    grows; it is read in pages. ``None`` when a page has another shape, the
    list is longer than ``MAX_RUN_PAGES`` pages, or the pages do not hold
    exactly the runs that GitHub counts (a run that starts between two reads
    moves the pages).
    """
    listed: list = []
    for page in range(1, MAX_RUN_PAGES + 1):
        runs = fetch(
            f"/repos/{ENCODER_REPOSITORY}/actions/workflows/{SIGNING_WORKFLOW}/runs"
            "?actor=github-actions%5Bbot%5D&event=workflow_dispatch"
            f"&created=%3E%3D{since}&per_page={PER_PAGE}&page={page}"
        )
        total = _field(runs, "total_count")
        entries = _field(runs, "workflow_runs")
        if (
            type(total) is not int
            or type(entries) is not list
            or len(entries) > PER_PAGE
        ):
            return None
        listed.extend(entries)
        if len(entries) < PER_PAGE:
            ids = {_field(run, "id") for run in listed}
            if len(ids) != len(listed) or total != len(listed):
                return None
            if not all(type(run_id) is int for run_id in ids):
                return None
            return listed
    return None


def unfinished_runs(fetch: Fetch, country: str) -> tuple[int, ...] | None:
    """The signing runs of ``country`` that have not ended, of any account.

    A run whose name does not show another country counts. A run that waits
    for a person to approve its environment has not ended. ``None`` when a
    list has another shape, or a status holds more than one page of runs.

    A run moves between the statuses, so a list for each status can miss it.
    The newest page of all runs is one moment and is read first. The lists
    for each status then normally find an older run.
    """
    found: set[int] = set()
    for status in (None, *UNFINISHED):
        runs = fetch(
            f"/repos/{ENCODER_REPOSITORY}/actions/workflows/{SIGNING_WORKFLOW}/runs"
            f"?{'' if status is None else f'status={status}&'}per_page={PER_PAGE}"
        )
        total = _field(runs, "total_count")
        entries = _field(runs, "workflow_runs")
        if type(total) is not int or type(entries) is not list:
            return None
        if len(entries) != (min(total, PER_PAGE) if status is None else total):
            return None
        for run in entries:
            run_id = _field(run, "id")
            title = _field(run, "display_title")
            now = _field(run, "status")
            if type(run_id) is not int or type(title) is not str:
                return None
            if type(now) is not str:
                return None
            named = _RUN_COUNTRY.fullmatch(title)
            if now != "completed" and (named is None or named.group(1) == country):
                found.add(run_id)
    return tuple(sorted(found))


def landing_stop(
    fetch: Fetch,
    query: auto_promotion_facts.Query,
    repository: str,
    country: str,
) -> tuple[str | None, auto_promotion_facts.LandingState]:
    """Why a new signature must wait, or none, and the state that was read.

    The runs come first: a run that ends between the two reads has opened its
    pull request by then, so the second read shows it.
    """
    unread = auto_promotion_facts.LandingState(None, None)
    runs = unfinished_runs(fetch, country)
    if runs is None:
        return "the unfinished signing runs were not read", unread
    if runs:
        shown = ", ".join(str(run_id) for run_id in runs[:5])
        return f"unfinished signing runs ({len(runs)}): {shown}", unread
    state = auto_promotion_facts.read_landing_state(query, repository)
    reasons = auto_promotion_gate.landing_reasons(
        state.corpus_pin_pull_requests, state.signed_pull_requests
    )
    return ("; ".join(reasons) or None), state


def prior_dispatches(listed: object, citation: str, since: object) -> int | None:
    """Automatic signing runs for ``citation`` started at or after ``since``.

    ``listed`` is the result of ``read_runs``. The run name ends with the
    citation. A candidate head has a trusted status only after its review, so
    a bot run for the citation after that time is a run for this head or a
    later one. ``None`` when the list was not read; the pass then skips the
    candidate.

    One run for one head: a run that failed, and a queue re-encode of the
    same citation by the bot, count too. That head then waits for a person
    or for a new head with a new review.

    The count is what GitHub lists now. It can be too high: any write
    account can make the bot start such a run from a branch workflow, which
    spends the one automatic run of a head and admits nothing. It can be too
    low only when an account with write access deletes a run; the pass then
    starts one more run for that head, which admits nothing by itself.
    """
    if type(listed) is not list or type(since) is not str or not _TIME.fullmatch(since):
        return None
    count = 0
    for run in listed:
        title = _field(run, "display_title")
        created = _field(run, "created_at")
        if (
            type(title) is not str
            or type(created) is not str
            or not _TIME.fullmatch(created)
        ):
            return None
        if created >= since and title.endswith(" " + citation):
            count += 1
    return count


def dispatch_inputs(
    repository: str,
    candidate: Candidate,
    citation: str,
    module_path: str,
    corpus_ref: str,
    rules_engine_ref: str,
) -> dict[str, str]:
    """The inputs of one reviewed-candidate promotion.

    The form of docs/reviewed-pr-promotion.md, "Dispatch". It does not set
    ``require_review_record``: the harness admission reads the records
    itself, and that reader would add one anonymous read to a run that has
    one to spare.
    """
    match = _REPOSITORY.fullmatch(repository)
    if match is None:
        raise ValueError("not a RuleSpec repository")
    wrapper = {
        "schema": "axiom-encode/reviewed-pr-promotion/v1",
        "rulespec_pr": candidate.number,
        "transaction": {
            "schema": "axiom-encode/atomic-source-transaction/v5",
            "source_bundle": [],
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [],
            "require_complete_source_unit": True,
            "manifest_only_refresh": False,
            "reviewed_candidate_promotion": True,
        },
    }
    return {
        "citation": citation,
        "country": match.group(1),
        "rulespec_ref": candidate.head,
        "pr_base_branch": candidate.branch,
        "corpus_ref": corpus_ref,
        "rules_engine_ref": rules_engine_ref,
        "replace_rulespec_path": module_path,
        "open_pr": "true",
        "source_bundle_json": json.dumps(wrapper, separators=(",", ":")),
    }


def _decoded(blob: object) -> bytes | None:
    content = _field(blob, "content")
    if _field(blob, "encoding") != "base64" or type(content) is not str:
        return None
    try:
        return base64.b64decode("".join(content.split()), validate=True)
    except ValueError:
        return None


def _inspect(
    fetch: Fetch,
    repository: str,
    candidate: Candidate,
    encoder_head_versioned: object,
    signing_encoder_version: object,
    landing: auto_promotion_facts.LandingState,
) -> tuple[dict[str, str] | None, str, bool]:
    """The dispatch inputs or none, a note, and whether the gate was asked."""
    root = f"/repos/{repository}"
    files = fetch(f"{root}/pulls/{candidate.number}/files?per_page={PER_PAGE}")
    unit = single_unit(files, candidate.body)
    if unit is None:
        return None, "not one new unit with one review record", False
    citation, module_path = unit
    since = first_trusted_status_time(
        fetch(f"{root}/commits/{candidate.head}/statuses?per_page={PER_PAGE}")
    )
    if since is None:
        return None, "no passed review status of an enrolled publisher", False
    prior = prior_dispatches(read_runs(fetch, since), citation, since)
    if prior is None:
        return None, "earlier automatic runs were not read", False
    if prior != 0:
        return None, "an automatic run was already started for this head", False
    description, reasons = auto_promotion_admission.decide(
        fetch,
        repository=repository,
        pull_request=candidate.number,
        head=candidate.head,
        units=((citation, module_path),),
        encoder_head_versioned=encoder_head_versioned,
        signing_encoder_version=signing_encoder_version,
        prior_dispatches=prior,
        corpus_pin_pull_requests=landing.corpus_pin_pull_requests,
        signed_pull_requests=landing.signed_pull_requests,
    )
    if description is None:
        return None, "the gate refuses: " + "; ".join(reasons), True
    pins = toolchain_pins(
        _decoded(fetch(f"{root}/contents/{TOOLCHAIN_PATH}?ref={candidate.head}"))
    )
    if pins is None:
        return None, "the head has no readable toolchain pins", True
    return (
        dispatch_inputs(repository, candidate, citation, module_path, *pins),
        "dispatch",
        True,
    )


def run_pass(
    fetch: Fetch,
    dispatch: Callable[[dict[str, str]], None],
    *,
    query: auto_promotion_facts.Query,
    repository: str,
    encoder_head_versioned: object,
    signing_encoder_version: object,
    dry_run: object = False,
) -> Outcome:
    """One pass: inspect the oldest candidates and start at most one run.

    ``dispatch`` is called at most once, and never while a switch is off or
    when ``dry_run`` is anything but ``False``. A read that fails ends the
    inspection of that candidate as a refusal; it never becomes a dispatch.
    """
    if not enabled():
        return Outcome(None, ("switched off: nothing read, nothing dispatched",))
    named = _REPOSITORY.fullmatch(repository) if type(repository) is str else None
    if named is None:
        return Outcome(None, ("not a RuleSpec repository",))
    if encoder_head_versioned is not True:
        # Signing is closed until the version bump; a run would be refused.
        return Outcome(None, ("the encoder main head is not covered by a bump",))
    try:
        main_head = _field(
            fetch(f"/repos/{repository}/git/ref/heads/main"), "object", "sha"
        )
        pulls: list = []
        for page in range(1, MAX_PULL_PAGES + 1):
            listed = fetch(
                # Newest change first: a candidate on the current ``main``
                # head was pushed after the last landing, so a long list of
                # old pull requests cannot push it off the pages that are
                # read. ``candidates`` puts them in order of age.
                f"/repos/{repository}/pulls?state=open&base=main&sort=updated"
                f"&direction=desc&per_page={PER_PAGE}&page={page}"
            )
            if type(listed) is not list:
                raise ValueError("not a list")
            pulls.extend(listed)
            if len(listed) < PER_PAGE:
                break
    except Exception as exc:  # noqa: BLE001 - a failed read ends the pass
        return Outcome(None, (f"the open pull requests were not read: {exc}",))
    notes: list[str] = []
    if len(pulls) >= MAX_PULL_PAGES * PER_PAGE:
        notes.append(
            f"more than {len(pulls)} open pull requests: the oldest changes were not read"
        )
    found = candidates(pulls, repository, main_head)
    if not found:
        return Outcome(None, tuple(notes) or ("no candidate",))
    try:
        stop, landing = landing_stop(fetch, query, repository, named.group(1))
    except Exception as exc:  # noqa: BLE001 - a failed read ends the pass
        return Outcome(None, (*notes, f"the signing runs were not read: {exc}"))
    if stop is not None:
        return Outcome(None, (*notes, f"a new signature must wait: {stop}"))
    asked = 0
    for candidate in found:
        if asked >= MAX_INSPECTED:
            break
        try:
            inputs, note, counted = _inspect(
                fetch,
                repository,
                candidate,
                encoder_head_versioned,
                signing_encoder_version,
                landing,
            )
        except Exception as exc:  # noqa: BLE001 - a failed read refuses
            inputs, note, counted = None, f"not read: {exc}", True
        asked += counted
        notes.append(f"#{candidate.number} {candidate.head[:12]}: {note}")
        if inputs is not None:
            if dry_run is not False:
                notes.append("dry run: no dispatch")
                return Outcome(None, tuple(notes))
            dispatch(inputs)
            return Outcome(inputs, tuple(notes))
    return Outcome(None, tuple(notes))
