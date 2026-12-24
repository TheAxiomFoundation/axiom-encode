"""Read the facts of one candidate for ``auto_promotion_gate.decide``.

The gate decides; this module reads. It turns live GitHub responses into one
``auto_promotion_gate.Facts`` and never decides anything itself.

Rules of the reader:

- It never raises for a response. A read that fails, a response of another
  shape and a list that is not completely read leave the fact unread
  (``None``, or a completeness flag that is not ``True``); the gate refuses
  every unread fact.
- It reads the candidate at one commit, ``head``, that the caller names. A
  pull request whose live head is another commit gives no head at all.
- It reads through the ``fetch`` it is given (the anonymous reader of the
  admission in a signing run). It holds no token and writes nothing.
- Five facts are not GitHub reads of the candidate and are passed in:
  whether the encoder main head is covered by a version bump, the version of
  the signing encoder, the number of earlier automatic runs for the head, and
  the two facts of ``read_landing_state``. That reader asks the GraphQL API,
  which needs a token, so the caller supplies a second callable for it.

See ``docs/automatic-promotion-signing.md``. Nothing here is active: the gate
is switched off and enrols no publisher.
"""

from __future__ import annotations

import base64
import hashlib
import re
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import yaml

from . import auto_promotion_gate as gate
from . import candidate_review_record, candidate_review_status

PER_PAGE: Final = 100
# Changed files and reviews: the admission's own bound of pages.
MAX_PAGES: Final = 10
MAX_FILE_BYTES: Final = 10 * 1024 * 1024
# The branches of a merge queue of ``main``: one temporary branch for each
# entry (``gh-readonly-queue/main/pr-<n>-<sha>``).
MERGE_QUEUE_REF_PREFIX: Final = "heads/gh-readonly-queue/main/"
_EXECUTABLE_KINDS: Final = frozenset({"parameter", "derived", "derived_relation"})
_SHA1 = re.compile(r"[0-9a-f]{40}")
_MODULE_SUFFIX: Final = ".yaml"
_COMPANION_SUFFIX: Final = ".test.yaml"

# The files of a RuleSpec repository that pin the corpus. A change of any
# value in them counts, also of one that is not the corpus: the first file
# holds the digest of the waiver set too.
CORPUS_PIN_PATHS: Final = frozenset(
    {".axiom/toolchain.toml", ".axiom/workflow-toolchain.toml"}
)
MANIFEST_PREFIX: Final = ".axiom/encoding-manifests/"
# GitHub lists at most 3,000 files of one pull request, and its count of the
# list stops there too. ``changedFiles`` is the full count.
MAX_FILE_PAGES: Final = 30

Fetch = Callable[[str], object]
# One GraphQL request: the query and its variables, giving the decoded answer.
Query = Callable[[str, dict[str, object]], object]

_FILES: Final = "totalCount pageInfo{hasNextPage endCursor} nodes{path}"
OPEN_PULL_REQUESTS_QUERY: Final = (
    "query($owner:String!,$name:String!,$after:String)"
    "{repository(owner:$owner,name:$name)"
    "{pullRequests(states:OPEN,first:100,after:$after,"
    "orderBy:{field:CREATED_AT,direction:ASC})"
    "{totalCount pageInfo{hasNextPage endCursor}"
    " nodes{number isDraft changedFiles files(first:100){" + _FILES + "}}}}}"
)
PULL_REQUEST_FILES_QUERY: Final = (
    "query($owner:String!,$name:String!,$number:Int!,$after:String)"
    "{repository(owner:$owner,name:$name){pullRequest(number:$number)"
    "{files(first:100,after:$after){" + _FILES + "}}}}"
)


def _read(fetch: Fetch, path: str) -> object:
    """One response, or ``None`` when the read fails."""

    try:
        return fetch(path)
    except Exception:  # noqa: BLE001 - a read that fails is an unread fact
        return None


def _field(value: object, *names: str) -> object:
    """A nested field of a JSON object, or ``None`` on any other shape."""

    for name in names:
        if type(value) is not dict:
            return None
        value = value.get(name)
    return value


def _pages(fetch: Fetch, path: str) -> tuple[list[dict], bool]:
    """Return (entries, complete) of one paged list of JSON objects."""

    entries: list[dict] = []
    for page in range(1, MAX_PAGES + 1):
        items = _read(fetch, f"{path}?per_page={PER_PAGE}&page={page}")
        if type(items) is not list or len(items) > PER_PAGE:
            return entries, False
        for item in items:
            if type(item) is not dict:
                return entries, False
            entries.append(item)
        if len(items) < PER_PAGE:
            return entries, True
    return entries, False


def companion_path(module_path: str) -> str:
    """The companion test file of a module path."""

    return module_path[: -len(_MODULE_SUFFIX)] + _COMPANION_SUFFIX


def rule_count(raw: bytes) -> int | None:
    """Executable rules in a module's bytes, or ``None`` when not readable.

    A rule is executable when its ``kind`` is one that the engine computes
    (the validator's ``_is_executable_rulespec_rule``). A module without a
    rule, which the landing lanes refuse as empty or as deferral-only, counts
    zero. Nothing of the encoder's harness is imported: the root provisioner
    may run this.
    """

    try:
        payload = yaml.safe_load(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001 - bytes that cannot be read are unread
        return None
    if type(payload) is not dict or payload.get("format") != "rulespec/v1":
        return None
    rules = payload.get("rules")
    if rules is None:
        return 0
    if type(rules) is not list:
        return None
    return sum(
        1
        for rule in rules
        if type(rule) is dict
        and str(rule.get("kind") or "").strip().lower() in _EXECUTABLE_KINDS
    )


def _file(fetch: Fetch, repository: str, head: str, path: str) -> bytes | None:
    """The bytes of one regular file at ``head``, or ``None``."""

    blob = _read(
        fetch,
        f"/repos/{repository}/contents/{urllib.parse.quote(path, safe='/')}?ref={head}",
    )
    if (
        type(blob) is not dict
        or blob.get("type") != "file"
        or blob.get("path") != path
        or blob.get("encoding") != "base64"
        or type(blob.get("content")) is not str
    ):
        return None
    try:
        raw = base64.b64decode("".join(blob["content"].splitlines()), validate=True)
    except ValueError:
        return None
    size = blob.get("size")
    if type(size) is not int or len(raw) != size or len(raw) > MAX_FILE_BYTES:
        return None
    return raw


def _unit(
    fetch: Fetch,
    repository: str,
    head: str | None,
    citation: object,
    module_path: object,
    records: Sequence[object] | None,
) -> gate.Unit:
    if (
        type(citation) is not str
        or type(module_path) is not str
        or not module_path.endswith(_MODULE_SUFFIX)
        or module_path.endswith(_COMPANION_SUFFIX)
    ):
        return gate.Unit(citation, module_path, None, None, None, None, None)
    companion = companion_path(module_path)
    module_raw = companion_raw = None
    if head is not None:
        module_raw = _file(fetch, repository, head, module_path)
        companion_raw = _file(fetch, repository, head, companion)
    record: object = None
    if records is not None:
        try:
            record = candidate_review_record.select_unit_record(
                records, citation=citation, rulespec_path=module_path
            )
        except Exception:  # noqa: BLE001 - no single record is an unread record
            record = None
    return gate.Unit(
        citation=citation,
        module_path=module_path,
        companion_path=companion,
        module_sha256=(
            None if module_raw is None else hashlib.sha256(module_raw).hexdigest()
        ),
        companion_sha256=(
            None if companion_raw is None else hashlib.sha256(companion_raw).hexdigest()
        ),
        rule_count=None if module_raw is None else rule_count(module_raw),
        record=record,
    )


def _changes_requested(reviews: Sequence[dict]) -> bool | None:
    """Whether any reviewer's latest decisive review requests changes.

    The rule of the admission (``_decisive_reviews``): reviews in id order,
    each reviewer's latest of approved, changes requested and dismissed. A
    review of an unknown state or without a positive integer id of itself
    and of its reviewer leaves the fact unread.
    """

    decisive: dict[int, str] = {}
    keyed = []
    for review in reviews:
        identity = review.get("id")
        reviewer = _field(review, "user", "id")
        if any(type(value) is not int or value <= 0 for value in (identity, reviewer)):
            return None
        keyed.append((identity, reviewer, review.get("state")))
    for _identity, reviewer, state in sorted(keyed, key=lambda item: item[0]):
        if state in ("CHANGES_REQUESTED", "APPROVED", "DISMISSED"):
            decisive[reviewer] = state
        elif state not in ("COMMENTED", "PENDING"):
            return None
    return any(state == "CHANGES_REQUESTED" for state in decisive.values())


def _merge_queue_entries(fetch: Fetch, repository: str) -> int | None:
    """Entries in the merge queue of ``main``, or ``None`` when not read.

    One read of the queue's temporary branches. A full page is not a
    complete read. This is a proxy, read once: GitHub makes a branch only for
    an entry that it is building, so an empty list is also seen just after an
    enqueue. An entry that lands moves ``main``, and the admission refuses a
    candidate whose base is not the ``main`` head at every revalidation.
    """

    refs = _read(
        fetch,
        f"/repos/{repository}/git/matching-refs/{MERGE_QUEUE_REF_PREFIX}"
        f"?per_page={PER_PAGE}",
    )
    if type(refs) is not list or len(refs) >= PER_PAGE:
        return None
    for ref in refs:
        name = _field(ref, "ref")
        if type(name) is not str or not name.startswith(
            "refs/" + MERGE_QUEUE_REF_PREFIX
        ):
            return None
    return len(refs)


@dataclass(frozen=True)
class LandingState:
    """Open pull requests that a new signature must wait for, by number.

    ``None`` when the list was not completely read; the gate then refuses. A
    pull request with more files than GitHub lists is in each tuple that it
    could belong to: nobody can tell from the list, and a number in the
    refusal tells which pull request to close.
    """

    # Not a draft (a queued pull request is not a draft) and changes a file
    # of ``CORPUS_PIN_PATHS``.
    corpus_pin_pull_requests: tuple[int, ...] | None
    # Changes an encoding manifest. Drafts count: the signing lane opens its
    # pull requests as drafts.
    signed_pull_requests: tuple[int, ...] | None


def _connection(
    read_page: Callable[[str | None], object], max_pages: int
) -> list[dict] | None:
    """Every node of one GraphQL connection, or ``None``.

    ``None`` also when the nodes are not as many as GitHub counts: an entry
    that opens or closes between two pages moves the pages.
    """

    nodes: list[dict] = []
    after: object = None
    for _ in range(max_pages):
        page = read_page(after)  # type: ignore[arg-type]
        entries = _field(page, "nodes")
        total = _field(page, "totalCount")
        more = _field(page, "pageInfo", "hasNextPage")
        if (
            type(entries) is not list
            or not all(type(entry) is dict for entry in entries)
            or type(total) is not int
            or type(more) is not bool
        ):
            return None
        nodes.extend(entries)
        if not more:
            return nodes if len(nodes) == total else None
        after = _field(page, "pageInfo", "endCursor")
        if type(after) is not str or not after:
            return None
    return None


def read_landing_state(query: Query, repository: str) -> LandingState:
    """Which open pull requests hold a new signature back.

    A manifest binds the corpus release, so a signed unit should land before
    the next one is signed, and nothing should be signed while a change of
    the pin is ready to land. This reads every open pull request, into any
    branch, with its changed files.

    Not seen: a signing run that has not opened its pull request yet (the
    caller looks at the unfinished runs), and the old path of a renamed file
    (the list holds the new one; a pin file that moves away breaks the
    required checks of its own pull request).
    """

    unread = LandingState(None, None)
    owner, _, name = repository.partition("/")

    def ask(text: str, *path: str, **variables: object) -> object:
        try:
            answer = query(text, {"owner": owner, "name": name, **variables})
        except Exception:  # noqa: BLE001 - a read that fails is an unread fact
            return None
        if type(answer) is not dict or answer.get("errors"):
            return None
        return _field(answer, "data", "repository", *path)

    pulls = _connection(
        lambda after: ask(OPEN_PULL_REQUESTS_QUERY, "pullRequests", after=after),
        MAX_PAGES,
    )
    if pulls is None:
        return unread
    pins: list[int] = []
    signed: list[int] = []
    seen: set[int] = set()
    for pull in pulls:
        number = pull.get("number")
        draft = pull.get("isDraft")
        changed = pull.get("changedFiles")
        if (
            type(number) is not int
            or number <= 0
            or number in seen
            or type(draft) is not bool
            or type(changed) is not int
        ):
            return unread
        seen.add(number)
        if changed != _field(pull, "files", "totalCount"):
            if not draft:
                pins.append(number)
            signed.append(number)
            continue

        def files_page(
            after: str | None, first: object = pull.get("files"), of: int = number
        ) -> object:
            if after is None:
                return first
            return ask(
                PULL_REQUEST_FILES_QUERY,
                "pullRequest",
                "files",
                number=of,
                after=after,
            )

        files = _connection(files_page, MAX_FILE_PAGES)
        if (
            files is None
            or len(files) != changed
            or not all(type(item.get("path")) is str for item in files)
        ):
            return unread
        paths = [str(item["path"]) for item in files]
        if not draft and not CORPUS_PIN_PATHS.isdisjoint(paths):
            pins.append(number)
        if any(path.startswith(MANIFEST_PREFIX) for path in paths):
            signed.append(number)
    return LandingState(tuple(pins), tuple(signed))


def read_facts(
    fetch: Fetch,
    *,
    repository: str,
    pull_request: int,
    head: str,
    units: Sequence[tuple[object, object]],
    encoder_head_versioned: object,
    signing_encoder_version: object,
    prior_dispatches: object,
    corpus_pin_pull_requests: object,
    signed_pull_requests: object,
) -> gate.Facts:
    """Read every fact of one candidate at ``head``.

    ``units`` names the candidate's units as (citation, module path) pairs,
    as the dispatch names them. The five last arguments are passed through
    to the gate unchanged.
    """

    root = f"/repos/{repository}"
    pull_path = f"{root}/pulls/{pull_request}"
    pull = _read(fetch, pull_path)
    if _field(pull, "number") != pull_request:
        pull = None
    live_head = _field(pull, "head", "sha")
    # The candidate is read at ``head`` only. A pull request that moved has no
    # head for the gate.
    head_sha = (
        head
        if type(head) is str and _SHA1.fullmatch(head) and live_head == head
        else None
    )
    base_sha = _field(pull, "base", "sha")
    main_head = _field(_read(fetch, root + "/git/ref/heads/main"), "object", "sha")

    comparison = None
    if head_sha is not None and type(base_sha) is str and _SHA1.fullmatch(base_sha):
        comparison = _read(fetch, f"{root}/compare/{base_sha}...{head_sha}")

    files, files_complete = _pages(fetch, pull_path + "/files")
    if _field(pull, "changed_files") != len(files):
        files_complete = False

    body = _field(pull, "body")
    records: list[dict] | None
    try:
        records = candidate_review_record.extract_records("" if body is None else body)
    except Exception:  # noqa: BLE001 - a body that cannot be read has no record
        records = None
    if pull is None or head_sha is None:
        records = None

    if head_sha is None:
        statuses: tuple[gate.CommitStatus, ...] = ()
        statuses_complete = False
    else:
        statuses, statuses_complete = candidate_review_status.read_statuses(
            fetch, repository, head_sha
        )

    reviews, reviews_complete = _pages(fetch, pull_path + "/reviews")
    changes_requested = _changes_requested(reviews) if reviews_complete else None
    if changes_requested is None:
        reviews_complete = False

    return gate.Facts(
        repository=repository,
        pr_state=_field(pull, "state"),
        pr_draft=_field(pull, "draft"),
        head_repository=_field(pull, "head", "repo", "full_name"),
        base_repository=_field(pull, "base", "repo", "full_name"),
        base_ref=_field(pull, "base", "ref"),
        base_sha=base_sha,
        head_sha=head_sha,
        main_head_sha=main_head,
        compare_status=_field(comparison, "status"),
        compare_merge_base_sha=_field(comparison, "merge_base_commit", "sha"),
        changed_files=tuple(
            gate.ChangedFile(item.get("filename"), item.get("status")) for item in files
        ),
        changed_files_complete=files_complete,
        units=tuple(
            _unit(fetch, repository, head_sha, citation, module_path, records)
            for citation, module_path in units
        ),
        statuses=statuses,
        statuses_complete=statuses_complete,
        changes_requested=changes_requested,
        reviews_complete=reviews_complete,
        encoder_head_versioned=encoder_head_versioned,
        signing_encoder_version=signing_encoder_version,
        merge_queue_entries=_merge_queue_entries(fetch, repository),
        prior_dispatches=prior_dispatches,
        corpus_pin_pull_requests=corpus_pin_pull_requests,
        signed_pull_requests=signed_pull_requests,
    )
