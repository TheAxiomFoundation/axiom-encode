"""Content-bound merge guard: evaluate one RuleSpec pull request.

The ``merge-guard`` CLI command and ``merge_guard_runner`` (command
``merge-guard-run``) call this evaluator. Both commands can run outside
``.github/workflows/merge-guard-runner.yml``. The Python runner accepts a
token-shaped ``MERGE_GUARD_TOKEN`` from its environment without checking the
ref, runner switch or credential provisioning.

The workflow's ``gate`` job requires ``refs/heads/main`` and
``vars.MERGE_GUARD_RUNNER_ENABLED`` equal to ``true``. The ``vars`` context
can supply organization values; the gate checks no repository-only origin.
The ``run`` job repeats the ref and switch checks and the checks of the
``country`` and ``pr`` inputs in its first step, then checks the App client ID
and private key. Its writer publishes only neutral shadow checks. Keep those checks out of required checks. The write
filter constrains its caller, not other code in the same job.

The design's checklist step 1 remains a precondition before anyone stores
the App key or changes the runner switch, shadow mode included. Options
(a), (b) and (c), and any complement, remain unchosen. Max must choose one
mechanism and any complement; maintainers must implement the choice, and a
fresh independent review must
verify the whole key-exposure boundary.
That boundary includes every job in any workflow that can select the
key-bearing environment, including new, replaced or modified workflows and
dynamic selectors, and who can land those workflows. It also includes all
pre-token steps and persistence, builds, installation, dependencies and their
hooks, interpreter startup, ``__init__.py``, the console entry point,
``signing_broker`` startup and the import closure. Options (a) and (b) need
a separate control that prevents other workflows from selecting the
key-bearing environment.
Recording the precondition does not satisfy it; this code does not implement
that boundary.

A holder of a valid App private key can mint tokens for any installation of
that App, within each installation's granted repositories and permissions,
while the key remains valid. One token's requested scope, one-hour lifetime
or revocation does not constrain independently minted tokens.

The v6 reader in ``applied_manifest_v6`` stays off behind
``V6_READER_ENABLED = False``. The production manifest writer emits v5. The
runner's enforcing mode (``merge_guard_runner.enforce``, change 3b) calls
``evaluate`` for a ``pull_request`` event and ``evaluate_merge_group`` for a
``merge_group`` event; no ruleset requires its workflow. See
``docs/content-bound-merge-guard.md`` for the design and activation holds.

The evaluator returns ``not_applicable`` in two cases:

* ``no_guarded_content``: every path in the complete tree delta appears on
  the allowlist of unvalidated locations, and every added or modified leaf
  has regular-file mode. The evaluator guards every other path, including
  jurisdiction directories, ``programs/``, ``.axiom/``, ``.github/``, root
  ledgers, tooling and new top-level entries.
* ``earlier_lane_v5``: the delta contains only RuleSpec module files and
  apply manifests with earlier schema labels. Each module file has a listing
  in its own manifest, and the required check passes on the current head in
  this PR's own ``pull_request`` run. The lane excludes changes to workflow
  files and the toolchain pin. The evaluator relies on that CI run for v5
  signature verification; it does not verify the signature itself or accept
  a schema label alone.
  The lane's scope proves that THIS pull request did not change the workflow
  files or the toolchain pin the run used. It proves nothing about an
  earlier pull request: whatever changed them and reached ``main`` is the
  base this run trusts. So this lane is only as strong as the control over
  changes to those files (design section 3, "Proposed three-class lane").

The evaluator returns ``fail`` when no lane covers the whole guarded delta.
For one ``applied-rulespec/v6`` promotion unit, it checks the complete scope,
canonical paths, signing-run binding and live approval from an enrolled
owner independent of the candidate author, dispatcher and every commit
author and committer. The approval must cover the same promotion scope and
primary, companion and manifest blobs as the current head, and the required
CI must pass on that head in this PR's own ``pull_request`` run. The
evaluator makes every read live through one injected ``fetch`` callable and
returns ``fail`` on an error, truncation or disagreement. A ``fail`` that
comes from a read the evaluator could not make whole carries
``EVIDENCE_INCOMPLETE_READ`` in its evidence, so a caller can tell "refused"
from "could not see" (``INCOMPLETE_READ_REASONS``, ``_Unread``).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import urllib.parse
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable

from axiom_encode.applied_manifest_v6 import is_promotion_repository
from axiom_encode.reviewed_pr_admission import (
    TRUSTED_SIGNING_REVIEWERS,
    AdmissionError,
    PromotionSelector,
    _pr_identity,
    _require_immutable_delta,
    github_json,
)
from axiom_encode.reviewed_pr_admission import _leaf_entries as _shared_leaf_entries
from axiom_encode.reviewed_pr_admission import _object as _shared_object
from axiom_encode.reviewed_pr_admission import _pages as _shared_pages
from axiom_encode.rulespec_citation_paths import (
    RULESPEC_ATOMIC_ROOTS,
    citation_rulespec_path,
)

# Schemas. The design (section 5) proposes the v6 manifest and its attestation
# scope, and no writer emits them yet. The evaluator accepts exactly the shape
# below and nothing else.
VERDICT_SCHEMA = "axiom-encode/content-bound-merge-guard-verdict/v1"
MERGE_REQUIREMENT = "axiom-encode/content-bound-merge-guard/v1"
MANIFEST_SCHEMA_V6 = "axiom-encode/applied-rulespec/v6"
ATTESTATION_SCOPE_SCHEMA = "axiom-encode/attestation-scope/v1"
ATTESTATION_VALIDATION = "encoder-main-complete-source"
ATTESTATION_OWNER_REVIEW = "none"
ATTESTATION_ORIGIN = "local-candidate"
PROMOTION_TOOL = "axiom-encode promote-reviewed-candidate"
MANIFEST_DIR = ".axiom/encoding-manifests"
MANIFEST_PREFIX = MANIFEST_DIR + "/"
# The only paths whose change the guard does not judge. They are not read by
# Git when it checks out module bytes or by the agent sessions that author,
# dispatch and approve, and validation does not read them, with one known
# exception: a rulespec-us test runs ``git check-ignore``, which reads
# ``.gitignore``. The proposed lane therefore treats ``.gitignore`` as control
# plane when it is on (``LANE_GUARDED_ROOT_FILES``); with the lane off the
# list is unchanged. This list is encoder policy: a RuleSpec
# pull request cannot change it. Every other path is guarded, including
# ``.gitattributes`` (it changes checked-out bytes and review diffs) and
# ``CLAUDE.md`` and ``.claude/`` (they steer agent sessions).
UNGUARDED_ROOT_FILES = frozenset(
    {".gitignore", "LICENSE", "LICENSE-CODE", "NOTICE", "README.md"}
)
# PROPOSAL, OFF (design section 10, question 0; not a maintainer decision).
# While this is False the classifier is unchanged: every change outside the
# manifest lanes has no lane and gets ``fail``. When True, three classes
# exist (``classify_path``): content keeps its lanes; a control-plane change
# needs one content-bound approval from an enrolled owner; a change made
# only of ``INFRASTRUCTURE_PATHS`` (none today) gets ``not_applicable``.
# Content mixed with
# anything else is refused in both states. The switch is a constant on
# encoder main, with no runtime override.
INFRASTRUCTURE_LANE_ENABLED = False
# Top-level directories of the control plane: what decides which validation
# runs and what it accepts, what a program computes, and what the agent
# sessions do. ``.axiom`` is default-deny: every file in it that is not an
# apply manifest. ``tests``, ``tools`` and ``bulk`` belong here because the
# required ``validate / validate`` check runs ``pytest tests`` from the pull
# request head, and those tests import modules of ``tools`` and ``bulk``.
# ``unit-classification`` holds the reviewed decisions that a signing run accepts
# as proof of a duty deferral.
CONTROL_PLANE_ROOT_DIRECTORIES = frozenset(
    {
        ".axiom",
        ".claude",
        ".github",
        "bulk",
        "programs",
        "tests",
        "tools",
        "unit-classification",
    }
)
# Paths the guard stands aside for. A path belongs here only when it is
# positively known that required validation neither executes nor reads it.
# No such path is established today, so the class is EMPTY: everything that
# is not content and not unknown is control plane.
INFRASTRUCTURE_PATHS: frozenset[str] = frozenset()
# Allowlisted root files that a required test reads. With the lane on they
# are control plane; with it off they stay unguarded, as on main.
LANE_GUARDED_ROOT_FILES = frozenset({".gitignore"})
# The receipt of a signed legacy replacement. Together with content it marks
# the "signed backfill" shape (rulespec-us#1470), which has no lane.
_LEGACY_REPLACEMENT_RECEIPT = re.compile(
    r"\.axiom/legacy-replacements/[0-9a-f]{64}\.json"
)
PATH_UNGUARDED = "unguarded"
PATH_CONTENT = "content"
PATH_CONTROL_PLANE = "control_plane"
PATH_INFRASTRUCTURE = "infrastructure"
PATH_UNKNOWN = "unknown"
# Names with a meaning to the classifier. A segment that equals one of them
# only after case folding is refused: on a case-insensitive checkout it is
# the guarded name.
_GUARDED_NAMES = (
    UNGUARDED_ROOT_FILES
    | CONTROL_PLANE_ROOT_DIRECTORIES
    | RULESPEC_ATOMIC_ROOTS
    | {"encoding-manifests", ".gitattributes", "CLAUDE.md"}
)
_GUARDED_NAMES_FOLDED = frozenset(name.casefold() for name in _GUARDED_NAMES)
_PATH_SEGMENT = re.compile(r"[!-.0-\[\]-~]+")  # printable ASCII, no "/" or "\\"
# Earlier apply-manifest schemas. Their lanes keep their own controls (the
# approval is checked before signing); this guard does not judge them.
EARLIER_MANIFEST_SCHEMAS = frozenset({"axiom-encode/applied-rulespec/v5"})

_V6_COMMON_FIELDS = frozenset(
    {
        "schema_version",
        "generated_at",
        "tool",
        "axiom_encode_version",
        "axiom_encode_git",
        "run_id",
        "citation",
        "candidate_rulespec_ref",
        "applied_files",
        "source_attestation",
        "validation_execution",
        "signature",
        "attestation_scope",
    }
)
# The repository waiver-set digest, or the per-file waiver bindings (#2092).
V6_MANIFEST_FIELD_VARIANTS = (
    _V6_COMMON_FIELDS | {"validation_waiver_set_sha256"},
    _V6_COMMON_FIELDS | {"validation_waiver_bindings"},
)
ATTESTATION_SCOPE_FIELDS = frozenset(
    {
        "schema",
        "validation",
        "owner_review",
        "origin",
        "candidate",
        "dispatcher",
        "merge_requirement",
    }
)
ATTESTATION_CANDIDATE_FIELDS = frozenset(
    {"repository", "pull_request", "head_sha", "base_sha", "author_id"}
)
ATTESTATION_DISPATCHER_FIELDS = frozenset({"id", "login"})

# Live policy the evaluator checks against.
ORGANISATION = "TheAxiomFoundation"
ENCODER_REPOSITORY = ORGANISATION + "/axiom-encode"
ENCODER_ROOT = "/repos/" + ENCODER_REPOSITORY
SIGNING_WORKFLOW_PATH = ".github/workflows/targeted-signed-reencode.yml"
REQUIRED_CHECK_NAME = "validate / validate"
REQUIRED_CHECK_APP_ID = 15368  # GitHub Actions
REQUIRED_CHECK_WORKFLOW_PATH = ".github/workflows/repository-checks.yml"
BLOCKING_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
MAX_MANIFEST_BLOBS = 256
MAX_BLOB_BYTES = 10 * 1024 * 1024

PASS = "pass"
FAIL = "fail"
NOT_APPLICABLE = "not_applicable"
EXIT_CODES = {PASS: 0, FAIL: 1, NOT_APPLICABLE: 3}

# Reason codes. One per refusal; tests assert them.
R_PASS = "content_bound_approval"
R_NO_GUARDED_CONTENT = "no_guarded_content"
R_EARLIER_LANE = "earlier_lane_v5"
R_INFRASTRUCTURE = "infrastructure_as_today"
R_CONTROL_PLANE_PASS = "control_plane_content_bound_approval"
R_SIGNED_BACKFILL = "signed_backfill_has_no_lane"
R_GUARDED_LEAF = "guarded_leaf_not_regular"
R_MANIFEST_REMOVED = "manifest_removed"
R_NO_LANE = "no_lane_for_guarded_change"
R_UNATTRIBUTED = "unattributed_commit"
R_CONTENT_NOT_COVERED = "content_not_covered"
R_UNKNOWN_SCHEMA = "unknown_manifest_schema"
R_MIXED_SCHEMAS = "mixed_manifest_schemas"
R_UNSUPPORTED_REPOSITORY = "unsupported_repository"
R_INVALID_REQUEST = "invalid_request"
R_READ_FAILED = "github_read_failed"
R_EVALUATION_ERROR = "evaluation_error"
R_PR_IDENTITY = "pr_identity"
R_PR_DRAFT = "pr_is_draft"
R_BASE_NOT_CURRENT = "base_not_current_main"
R_DELTA_INCOMPLETE = "delta_incomplete"
R_DELTA_DISAGREES = "delta_disagrees"
R_TOO_MANY_MANIFESTS = "too_many_manifests"
R_BLOB_UNREADABLE = "blob_unreadable"
R_MANIFEST_UNPARSEABLE = "manifest_unparseable"
R_MULTIPLE_V6 = "multiple_v6_manifests"
R_MANIFEST_SHAPE = "manifest_shape"
R_MANIFEST_CANDIDATE = "manifest_candidate_mismatch"
R_CITATION = "citation_not_canonical"
R_MANIFEST_PATH = "manifest_path_not_canonical"
R_SCOPE_PATHS = "scope_paths"
R_SCOPE_NOT_NEW = "scope_not_new_module"
R_APPLIED_FILES = "applied_files_mismatch"
R_RUN = "signing_run_not_bound"
R_DISPATCHER_MISMATCH = "dispatcher_mismatch"
R_DISPATCHER_NOT_ENROLLED = "dispatcher_not_enrolled"
R_REVIEWS = "reviews_unreadable"
R_CHANGES_REQUESTED = "changes_requested"
R_COMMITS = "commits_unreadable"
R_NO_APPROVAL = "no_approval"
R_NOT_ENROLLED = "approver_not_enrolled"
R_IS_AUTHOR = "approver_is_author"
R_IS_DISPATCHER = "approver_is_dispatcher"
R_AUTHORED_COMMITS = "approver_authored_commits"
R_NOT_CONTENT_BOUND = "approval_not_content_bound"
R_NO_COUNTING_APPROVAL = "no_independent_content_bound_approval"
R_CI = "ci_not_green"
R_CHANGED = "changed_during_evaluation"
R_MERGE_GROUP_BASE = "merge_group_base_not_main"
R_MERGE_GROUP_TREE = "merge_group_tree_differs"
R_MERGE_GROUP_ANCESTRY = "merge_group_not_on_base"

# Reasons that always mean "a read was incomplete or unreadable", whatever
# raised them: a truncated tree, a listing past its page bound, a blob that
# cannot be read whole, two reads of one delta that disagree, a request that
# failed, an error nobody foresaw, an evaluation that did not happen. The
# verdict stays ``fail``. It is not a decision about the pull request: the
# evaluator could not see all of it. ``evaluate`` marks every such verdict
# with ``EVIDENCE_INCOMPLETE_READ`` in its evidence.
#
# Other reasons are mixed. ``ci_not_green`` is a decision when the required
# check is red and an incomplete read when its listing does not add up. For
# those the mark is set by what failed, not by the reason: a response that is
# not the complete, well-formed object or list its read asked for raises
# ``_Unread`` (see ``_refuse_as``).
INCOMPLETE_READ_REASONS = frozenset(
    {
        R_READ_FAILED,
        R_EVALUATION_ERROR,
        R_INVALID_REQUEST,
        R_DELTA_INCOMPLETE,
        R_DELTA_DISAGREES,
        R_BLOB_UNREADABLE,
        R_REVIEWS,
        R_COMMITS,
    }
)
# Evidence key of a verdict whose evaluation did not read everything it
# needed. Present (``True``) only then. Such a verdict is never ``pass`` or
# ``not_applicable``: only a ``_Refusal`` or an unforeseen error sets it.
EVIDENCE_INCOMPLETE_READ = "incomplete_read"

_SHA = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LOGIN = re.compile(r"[A-Za-z0-9-]{1,39}")
_RUN_ID = re.compile(r"[1-9][0-9]{0,19}")
# rulespec-<country> and rulespec-<country>-<subdivision> repositories.
_REPOSITORY = re.compile(r"rulespec-([a-z]{2})(-[a-z0-9]+)*")
_REGULAR = ("blob", "100644")
_JURISDICTION = re.compile(r"[a-z]{2}(-[a-z0-9]+)*")


@dataclass(frozen=True)
class Verdict:
    """One evaluation result. ``evidence`` holds what was established."""

    verdict: str
    reason: str
    detail: str = ""
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "schema": VERDICT_SCHEMA,
            "verdict": self.verdict,
            "reason": self.reason,
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }


class _Refusal(AdmissionError):
    def __init__(self, reason: str, detail: str = "", *, unread: bool = False):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail
        # True when the refusal comes from a read that was incomplete or
        # unreadable, not from what a complete read showed.
        self.unread = unread is True or reason in INCOMPLETE_READ_REASONS


class _Unread(AdmissionError):
    """A response is not the complete, well-formed answer to its read.

    Not an object, not a list, a truncated tree, a listing past its page
    bound, a count that does not add up, a field GitHub always sends that is
    absent or ill-typed. The evaluator saw less than it asked for.
    """


@contextmanager
def _refuse_as(reason: str):
    """Give a reason code to a refusal raised by a shared admission helper.

    An ``_Unread`` keeps its meaning under every reason: the refusal carries
    ``unread`` and the verdict the incomplete-read mark.
    """
    try:
        yield
    except _Refusal:
        raise
    except AdmissionError as exc:
        raise _Refusal(reason, str(exc), unread=isinstance(exc, _Unread)) from exc


def _shape_reader(helper):
    """A shared response-shape helper whose refusal is an ``_Unread``.

    ``_object``, ``_pages`` and ``_leaf_entries`` refuse only a response that
    is not what its read asked for (no object, no list, more than a page, the
    page bound, a truncated or malformed tree). None of them decides anything
    about the pull request.
    """

    def wrapped(*args, **kwargs):
        try:
            return helper(*args, **kwargs)
        except _Refusal:
            raise
        except AdmissionError as exc:
            raise _Unread(str(exc)) from exc

    wrapped.__name__ = helper.__name__
    wrapped.__doc__ = helper.__doc__
    return wrapped


_object = _shape_reader(_shared_object)
_pages = _shape_reader(_shared_pages)
_leaf_entries = _shape_reader(_shared_leaf_entries)


def _fields(value: object, label: str, *keys: str) -> dict:
    """``value`` as an object that HAS every one of ``keys``.

    The rule for every read: a key the evaluator needs that is absent from
    the response is an incomplete read (``_Unread``), whatever the reason
    code of the step. A key that is present with another value than the
    guard requires is a decision. An empty object is therefore never a
    decision: ``{}`` for a comparison, a workflow run or the pull request
    itself says nothing about the pull request.
    """
    found = _object(value, label)
    missing = [key for key in keys if key not in found]
    if missing:
        raise _Unread(f"GitHub {label} lacks {', '.join(sorted(missing))}")
    return found


_PR_FIELDS = ("number", "state", "merged", "draft", "head", "base", "user")


def _pull_request(value: object, label: str) -> dict:
    """A pull request object with every field the evaluator reads."""
    pull = _fields(value, label, *_PR_FIELDS)
    _fields(pull["head"], label + " head", "sha", "ref", "repo")
    _fields(pull["base"], label + " base", "sha", "ref", "repo")
    _fields(pull["user"], label + " author", "id")
    return pull


def _ancestry(read: Callable[[str], object], path: str) -> tuple[object, object]:
    """One comparison: its ``status`` and the commit id of its merge base."""
    comparison = _fields(read(path), "ancestry", "status", "merge_base_commit")
    fork = _fields(comparison["merge_base_commit"], "merge base", "sha")["sha"]
    if not isinstance(comparison["status"], str) or not isinstance(fork, str):
        raise _Unread("GitHub ancestry names no status or no merge base")
    return comparison["status"], fork


@dataclass(frozen=True)
class _Target:
    """The fields ``_pr_identity`` reads from a promotion selector."""

    pr: int
    head: str
    branch: str
    repository: str


@dataclass(frozen=True)
class _Manifest:
    citation: str
    run_id: str
    applied: dict
    dispatcher_id: int
    dispatcher_login: str
    candidate_head: str
    candidate_base: str


def _reader(fetch: Callable[[str], object]) -> Callable[[str], object]:
    def read(path: str) -> object:
        try:
            return fetch(path)
        except _Refusal:
            raise
        except Exception as exc:  # HTTP error, redirect, rate limit, bad JSON
            raise _Refusal(R_READ_FAILED, type(exc).__name__) from exc

    return read


def _strict_int(value: object) -> bool:
    return type(value) is int and value > 0


def _delta(base: dict[str, dict], head: dict[str, dict]) -> dict[str, str]:
    """The leaf delta of two complete trees, with no mode restriction.

    ``_require_immutable_delta`` refuses any changed non-regular blob, which is
    right for a promotion and wrong for deciding applicability: a maintenance
    pull request may add an executable script.
    """

    def identity(entry):
        return None if entry is None else (entry["type"], entry["mode"], entry["sha"])

    delta = {}
    for path in base.keys() | head.keys():
        old, new = base.get(path), head.get(path)
        if identity(old) != identity(new):
            delta[path] = (
                "added" if old is None else "removed" if new is None else "modified"
            )
    return delta


def _blob(read: Callable[[str], object], root: str, sha: str) -> bytes:
    """Read one blob and prove its bytes hash to the requested Git object id."""
    with _refuse_as(R_BLOB_UNREADABLE):
        blob = _object(read(f"{root}/git/blobs/{sha}"), "blob")
        if blob.get("sha") != sha or blob.get("encoding") != "base64":
            raise AdmissionError("blob identity or encoding differs")
        try:
            raw = base64.b64decode("".join(blob["content"].splitlines()), validate=True)
        except (KeyError, TypeError, AttributeError, ValueError, binascii.Error) as exc:
            raise AdmissionError("blob encoding is invalid") from exc
        if len(raw) != blob.get("size") or len(raw) > MAX_BLOB_BYTES:
            raise AdmissionError("blob size differs or exceeds its bound")
        if hashlib.sha1(b"blob %d\x00" % len(raw) + raw).hexdigest() != sha:
            raise AdmissionError("blob bytes do not hash to the Git object id")
    return raw


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise ValueError("non-finite JSON number")


def _parse_json_object(raw: bytes) -> dict:
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise _Refusal(R_MANIFEST_UNPARSEABLE, type(exc).__name__) from exc
    if not isinstance(payload, dict):
        raise _Refusal(R_MANIFEST_UNPARSEABLE, "manifest is not a JSON object")
    return payload


def _parse_manifest(
    payload: dict, *, repository: str, number: int, author_id: int
) -> _Manifest:
    """Accept exactly the v6 promotion shape of the design, section 5."""

    def shape(condition: bool, detail: str):
        if not condition:
            raise _Refusal(R_MANIFEST_SHAPE, detail)

    shape(
        any(set(payload) == fields for fields in V6_MANIFEST_FIELD_VARIANTS),
        "field set is not the v6 promotion contract",
    )
    shape(payload["schema_version"] == MANIFEST_SCHEMA_V6, "schema version")
    shape(payload["tool"] == PROMOTION_TOOL, "tool is not the promotion command")
    citation, run_id = payload["citation"], payload["run_id"]
    shape(isinstance(citation, str) and bool(citation), "citation")
    shape(isinstance(run_id, str) and bool(_RUN_ID.fullmatch(run_id)), "run_id")
    ref = payload["candidate_rulespec_ref"]
    shape(isinstance(ref, str) and bool(_SHA.fullmatch(ref)), "candidate ref")
    for name in ("source_attestation", "validation_execution", "signature"):
        shape(isinstance(payload[name], dict) and bool(payload[name]), name)

    applied = payload["applied_files"]
    shape(isinstance(applied, list) and len(applied) == 2, "applied_files")
    digests = {}
    for item in applied:
        shape(
            isinstance(item, dict)
            and set(item) == {"path", "sha256"}
            and isinstance(item["path"], str)
            and isinstance(item["sha256"], str)
            and bool(_SHA256.fullmatch(item["sha256"]))
            and item["path"] not in digests,
            "applied_files entry",
        )
        digests[item["path"]] = item["sha256"]

    scope = payload["attestation_scope"]
    shape(
        isinstance(scope, dict) and set(scope) == ATTESTATION_SCOPE_FIELDS,
        "attestation_scope fields",
    )
    shape(scope["schema"] == ATTESTATION_SCOPE_SCHEMA, "attestation_scope schema")
    shape(scope["validation"] == ATTESTATION_VALIDATION, "attestation validation")
    shape(scope["owner_review"] == ATTESTATION_OWNER_REVIEW, "attestation owner_review")
    shape(scope["origin"] == ATTESTATION_ORIGIN, "attestation origin")
    shape(scope["merge_requirement"] == MERGE_REQUIREMENT, "merge_requirement")
    candidate, dispatcher = scope["candidate"], scope["dispatcher"]
    shape(
        isinstance(candidate, dict)
        and set(candidate) == ATTESTATION_CANDIDATE_FIELDS
        and _strict_int(candidate["pull_request"])
        and _strict_int(candidate["author_id"])
        and all(
            isinstance(candidate[name], str) and bool(_SHA.fullmatch(candidate[name]))
            for name in ("head_sha", "base_sha")
        ),
        "attestation candidate",
    )
    shape(
        isinstance(dispatcher, dict)
        and set(dispatcher) == ATTESTATION_DISPATCHER_FIELDS
        and _strict_int(dispatcher["id"])
        and isinstance(dispatcher["login"], str)
        and bool(_LOGIN.fullmatch(dispatcher["login"])),
        "attestation dispatcher",
    )
    if (
        candidate["repository"] != repository
        or candidate["pull_request"] != number
        or candidate["author_id"] != author_id
        or candidate["head_sha"] != ref
    ):
        raise _Refusal(
            R_MANIFEST_CANDIDATE,
            "manifest names another repository, pull request, author or candidate",
        )
    return _Manifest(
        citation=citation,
        run_id=run_id,
        applied=digests,
        dispatcher_id=dispatcher["id"],
        dispatcher_login=dispatcher["login"],
        candidate_head=candidate["head_sha"],
        candidate_base=candidate["base_sha"],
    )


def _effective_reviews(reviews: list[dict]) -> dict[int, dict]:
    """The latest decisive review of each reviewer, as admission computes it.

    A review whose account was deleted (``user`` is null) is ignored: it can
    never count as an approval and is not an enrolled or associated blocker.
    """
    decisive: dict[int, dict] = {}
    for review in reviews:
        if not _strict_int(review.get("id")):
            raise AdmissionError("review lacks a numeric identity")
    for review in sorted(reviews, key=lambda item: item["id"]):
        state = review.get("state")
        if state not in {
            "CHANGES_REQUESTED",
            "APPROVED",
            "DISMISSED",
            "COMMENTED",
            "PENDING",
        }:
            raise AdmissionError("unknown review state")
        if review.get("user") is None:
            continue
        identity = _object(review["user"], "reviewer").get("id")
        if not _strict_int(identity):
            raise AdmissionError("reviewer lacks a numeric identity")
        if state in {"CHANGES_REQUESTED", "APPROVED", "DISMISSED"}:
            decisive[identity] = review
    return decisive


def _actor_ids(commit: dict) -> set[int]:
    """GitHub-attributed author and committer of one commit.

    A commit whose author or committer GitHub cannot attribute refuses: the
    evaluator cannot tell that the approver did not write it.
    """
    ids = set()
    for role in ("author", "committer"):
        if role not in commit:
            raise _Unread(f"commit entry lacks its {role}")
        account = commit.get(role)
        if account is None:
            raise _Refusal(
                R_UNATTRIBUTED, f"commit {commit.get('sha')} has no GitHub {role}"
            )
        identity = _object(account, "commit account").get("id")
        if not _strict_int(identity):
            raise AdmissionError("commit account lacks a numeric identity")
        ids.add(identity)
    return ids


def _commit_shas(commits: list[dict]) -> list[str]:
    shas = [commit.get("sha") for commit in commits]
    if len(set(shas)) != len(shas) or not all(
        isinstance(sha, str) and _SHA.fullmatch(sha) for sha in shas
    ):
        raise AdmissionError("invalid or duplicate commit list")
    return shas


def _main_tip(read: Callable[[str], object], root: str) -> str:
    main = _fields(read(root + "/git/ref/heads/main"), "main ref", "object")
    sha = _fields(main["object"], "main object", "sha")["sha"]
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        raise _Unread("main ref is not an exact commit")
    return sha


def _is_ancestor(
    read: Callable[[str], object], root: str, ancestor: str, descendant: str
) -> bool:
    """Whether ``ancestor`` is ``descendant`` or one of its ancestors."""
    if ancestor == descendant:
        return True
    status, fork = _ancestry(read, f"{root}/compare/{ancestor}...{descendant}")
    return status == "ahead" and fork == ancestor


def _signing_run(
    read: Callable[[str], object], run_id: str
) -> tuple[int, int, str, str, int | None]:
    """Snapshot a successful encoder-main dispatch and its observed attempt."""
    run = _fields(
        read(f"{ENCODER_ROOT}/actions/runs/{run_id}"),
        "signing run",
        "id",
        "repository",
        "event",
        "path",
        "head_branch",
        "head_sha",
        "status",
        "conclusion",
        "actor",
        "triggering_actor",
        "run_attempt",
    )
    _fields(run["repository"], "run repository", "full_name")
    actor = _fields(run["actor"], "run actor", "id")
    trigger = _fields(run["triggering_actor"], "triggering actor", "id", "login")
    commit = run.get("head_sha")
    if (
        str(run.get("id")) != run_id
        or _object(run.get("repository"), "run repository").get("full_name")
        != ENCODER_REPOSITORY
        or run.get("event") != "workflow_dispatch"
        or run.get("path") != SIGNING_WORKFLOW_PATH
        or run.get("head_branch") != "main"
        or not isinstance(commit, str)
        or not _SHA.fullmatch(commit)
        or run.get("status") != "completed"
        or run.get("conclusion") != "success"
        or not _strict_int(actor.get("id"))
        or not _strict_int(trigger.get("id"))
        or ("run_attempt" in run and not _strict_int(run["run_attempt"]))
    ):
        raise AdmissionError(
            "manifest run is not a successful central main signing dispatch"
        )
    # ``head_branch`` is a name; a tag or another ref may carry it. The run's
    # commit must be on the encoder's protected ``main`` history.
    if not _is_ancestor(read, ENCODER_ROOT, commit, _main_tip(read, ENCODER_ROOT)):
        raise AdmissionError("signing run commit is not on encoder main")
    return (
        actor["id"],
        trigger["id"],
        trigger.get("login"),
        commit,
        run.get("run_attempt"),
    )


def _require_green_ci(
    read: Callable[[str], object], root: str, head: str, number: int
) -> frozenset[tuple[int | None, str, int | None]]:
    name = urllib.parse.quote(REQUIRED_CHECK_NAME, safe="")
    listing = _object(
        read(
            f"{root}/commits/{head}/check-runs"
            f"?check_name={name}&filter=latest&per_page=100"
        ),
        "check runs",
    )
    runs = listing.get("check_runs")
    if (
        not isinstance(runs, list)
        or type(listing.get("total_count")) is not int
        or listing["total_count"] != len(runs)
    ):
        # More runs than one page, or a listing that is not a listing: the
        # evaluator did not see every run with the required name.
        raise _Unread("required check listing is incomplete")
    if not runs:
        raise AdmissionError("required check is absent")
    repository = root.removeprefix("/repos/")
    pattern = re.compile(
        re.escape(f"https://github.com/{repository}/actions/runs/")
        + r"([1-9][0-9]{0,19})/job/[1-9][0-9]{0,19}"
    )
    identities = set()
    for run in runs:
        run = _fields(
            run,
            "check run",
            "name",
            "app",
            "head_sha",
            "status",
            "conclusion",
            "details_url",
        )
        _fields(run["app"], "check app", "id")
        match = pattern.fullmatch(str(run.get("details_url", "")))
        if (
            run.get("name") != REQUIRED_CHECK_NAME
            or _object(run.get("app"), "check app").get("id") != REQUIRED_CHECK_APP_ID
            or run.get("head_sha") != head
            or run.get("status") != "completed"
            or run.get("conclusion") != "success"
            or match is None
            or ("id" in run and not _strict_int(run["id"]))
        ):
            raise AdmissionError("required check is not green on the current head")
        workflow = _fields(
            read(f"{root}/actions/runs/{match.group(1)}"),
            "check workflow run",
            "id",
            "event",
            "path",
            "head_sha",
            "status",
            "conclusion",
            "repository",
            "head_repository",
            "pull_requests",
            "run_attempt",
        )
        _fields(workflow["repository"], "run repository", "full_name")
        pulls = workflow.get("pull_requests")
        if (
            str(workflow.get("id")) != match.group(1)
            or workflow.get("event") != "pull_request"
            or workflow.get("path") != REQUIRED_CHECK_WORKFLOW_PATH
            or workflow.get("head_sha") != head
            or workflow.get("status") != "completed"
            or workflow.get("conclusion") != "success"
            or _object(workflow.get("repository"), "run repository").get("full_name")
            != repository
            or _object(workflow.get("head_repository"), "run head repository").get(
                "full_name"
            )
            != repository
            or ("run_attempt" in workflow and not _strict_int(workflow["run_attempt"]))
            or not isinstance(pulls, list)
            or not any(
                isinstance(pull, dict)
                and pull.get("number") == number
                and _object(pull.get("head"), "run PR head").get("sha") == head
                for pull in pulls
            )
        ):
            raise AdmissionError(
                "required check did not come from this PR's pull_request run"
            )
        identities.add((run.get("id"), run["details_url"], workflow.get("run_attempt")))
    return frozenset(identities)


def _manifest_area(path: str) -> str | None:
    """Classify a path against the apply-manifest directories.

    Manifests live at ``.axiom/encoding-manifests/`` of the repository root
    and of each jurisdiction directory (``us-co/.axiom/encoding-manifests/``).
    Returns the directory prefix (``""`` or ``"us-co/"``) for a file under a
    manifest directory, ``"leaf"`` for a leaf at ``.axiom`` or at the manifest
    directory itself (it replaces a directory), and ``None`` otherwise.
    """
    parts = path.split("/")
    for depth in (0, 1):
        if parts[depth : depth + 1] != [".axiom"]:
            continue
        if len(parts) == depth + 1:
            return "leaf"
        if parts[depth + 1] == "encoding-manifests":
            if len(parts) == depth + 2:
                return "leaf"
            return "".join(part + "/" for part in parts[:depth])
    return None


def _is_unguarded(path: str) -> bool:
    """Whether a path, matched whole, is on the allowlist."""
    return path in UNGUARDED_ROOT_FILES


def _has_module_shape(path: str) -> bool:
    parts = path.split("/")
    return (
        path.endswith(".yaml")
        and not any(part.startswith(".") for part in parts)
        and (
            (parts[0] in RULESPEC_ATOMIC_ROOTS and len(parts) >= 2)
            or (
                len(parts) >= 3
                and _JURISDICTION.fullmatch(parts[0]) is not None
                and parts[1] in RULESPEC_ATOMIC_ROOTS
            )
        )
    )


def _base_jurisdictions(base_leaves: dict[str, dict]) -> frozenset[str]:
    """Top-level directories that hold RuleSpec modules on the base."""
    return frozenset(
        path.split("/")[0]
        for path in base_leaves
        if _has_module_shape(path) and path.split("/")[0] not in RULESPEC_ATOMIC_ROOTS
    )


def _is_module_path(path: str, jurisdictions: frozenset[str]) -> bool:
    """A RuleSpec module file of an earlier lane, by path alone.

    ``<jurisdiction>/<root>/.../<name>.yaml`` under a jurisdiction that
    already holds modules on the base, or ``<atomic root>/.../<name>.yaml``
    at the root of a jurisdiction repository. Nothing under ``.axiom``,
    ``.github``, ``programs`` or another top-level directory is a module
    file, and a new jurisdiction has no lane.
    """
    head = path.split("/")[0]
    return _has_module_shape(path) and (
        head in RULESPEC_ATOMIC_ROOTS or head in jurisdictions
    )


def _well_formed(path: object) -> bool:
    """A canonical repository path the classifier may reason about."""
    if not isinstance(path, str) or not path:
        return False
    for segment in path.split("/"):
        if (
            _PATH_SEGMENT.fullmatch(segment) is None
            or segment in {".", ".."}
            or (
                segment.casefold() in _GUARDED_NAMES_FOLDED
                and segment not in _GUARDED_NAMES
            )
        ):
            return False
    return True


def classify_path(path: str, jurisdictions: frozenset[str]) -> str:
    """Sort one changed path into a class, from the path alone.

    - ``unknown``: a path that is not canonical (empty, an empty or dot
      segment, a backslash, a control or non-ASCII character, a guarded name
      in another case), and any top-level directory no class names. No lane.
    - ``unguarded``: the root files of ``UNGUARDED_ROOT_FILES``, without
      ``LANE_GUARDED_ROOT_FILES`` (``.gitignore``), which is control plane.
    - ``content``: where generated RuleSpec and its manifests live. Every
      path at or under a jurisdiction directory (one that holds modules on
      the base, or any name of jurisdiction shape, so a new jurisdiction is
      never another class), every path at or under an atomic root at the
      repository root, and every apply-manifest directory. The class is
      deliberately wide: ``us-mo/manual/...``, ``us-az/.axiom/...`` and
      ``us-az/README.md`` are content, because the encoder does not own the
      list of what the engine loads below a jurisdiction.
    - ``infrastructure``: exactly ``INFRASTRUCTURE_PATHS``, which is empty.
    - ``control_plane``: everything else that a class names. All of
      ``CONTROL_PLANE_ROOT_DIRECTORIES`` (``.axiom`` without its manifests;
      ``tests``, ``tools`` and ``bulk``, which required validation executes
      from the pull request head) and every file at the repository root off
      the allowlist (the ``known-*.yaml`` registers,
      ``oracle-coverage-pending.yaml``, ``household-choices.yaml``,
      ``.gitattributes``, ``CLAUDE.md``, and any new root file).
    """
    if not _well_formed(path):
        return PATH_UNKNOWN
    if path in LANE_GUARDED_ROOT_FILES:
        return PATH_CONTROL_PLANE
    if _is_unguarded(path):
        return PATH_UNGUARDED
    head = path.split("/")[0]
    if (
        _manifest_area(path) is not None
        or head in RULESPEC_ATOMIC_ROOTS
        or head in jurisdictions
        or _JURISDICTION.fullmatch(head) is not None
    ):
        return PATH_CONTENT
    if path in INFRASTRUCTURE_PATHS:
        return PATH_INFRASTRUCTURE
    if "/" not in path or head in CONTROL_PLANE_ROOT_DIRECTORIES:
        return PATH_CONTROL_PLANE
    return PATH_UNKNOWN


def _control_plane_verdict(
    read,
    root,
    pr_path,
    before,
    target,
    identity,
    base,
    head,
    base_leaves,
    head_leaves,
    delta,
    evidence,
) -> Verdict:
    """One content-bound approval from an enrolled owner, for the whole delta.

    The binding is the one of the v6 lane, over every path of the delta: an
    approval on commit ``C`` counts when the delta of ``C`` against its merge
    base with ``main`` has the same paths and, for each path, the same blob
    (or the same absence) as the head on the new side and as the current base
    on the old side. There is no manifest, no signature and
    no dispatcher. The approver is enrolled, is not the pull request author,
    and is not the author or committer of any commit.
    """
    number, author_id = target.pr, identity[1]
    if before.get("draft") is not False:
        raise _Refusal(R_PR_DRAFT, "a draft pull request has no merge verdict")
    with _refuse_as(R_COMMITS):
        commits = _pages(read, pr_path + "/commits")
        commit_shas = _commit_shas(commits)
        if before.get("commits") != len(commits) or head not in commit_shas:
            raise AdmissionError("PR commit list is incomplete")
        commit_actors: set[int] = set()
        for commit in commits:
            commit_actors |= _actor_ids(commit)
    with _refuse_as(R_REVIEWS):
        reviews = _pages(read, pr_path + "/reviews")
        effective = _effective_reviews(reviews)
    for reviewer_id, review in effective.items():
        if review["state"] == "CHANGES_REQUESTED" and (
            reviewer_id in TRUSTED_SIGNING_REVIEWERS
            or review.get("author_association") in BLOCKING_ASSOCIATIONS
            or not isinstance(review.get("author_association"), str)
        ):
            raise _Refusal(R_CHANGES_REQUESTED, f"review {review['id']}")

    def leaf(leaves, path):
        entry = leaves.get(path)
        return None if entry is None else (entry["type"], entry["mode"], entry["sha"])

    def content_bound(commit):
        if not isinstance(commit, str) or commit not in commit_shas:
            return False
        with _refuse_as(R_DELTA_INCOMPLETE):
            ancestry = _object(read(f"{root}/compare/{base}...{commit}"), "ancestry")
            fork = _object(ancestry.get("merge_base_commit"), "merge base").get("sha")
            if not isinstance(fork, str) or not _SHA.fullmatch(fork):
                raise AdmissionError("approved commit has no merge base with main")
            approved = _leaf_entries(
                _object(read(f"{root}/git/trees/{commit}?recursive=1"), "approved tree")
            )
            forked = _leaf_entries(
                _object(read(f"{root}/git/trees/{fork}?recursive=1"), "fork tree")
            )
        # Both sides of the change: what the approver saw replaced (the fork
        # tree) is what the head replaces (the base tree), and what the
        # approver saw added is what the head adds. Without the first half an
        # approval would survive main changing the same file under it.
        return set(_delta(forked, approved)) == set(delta) and all(
            leaf(approved, path) == leaf(head_leaves, path)
            and leaf(forked, path) == leaf(base_leaves, path)
            for path in delta
        )

    approvals, rejected = [], []
    for reviewer_id in sorted(effective):
        review = effective[reviewer_id]
        if review["state"] != "APPROVED":
            continue
        reviewer = review["user"]
        if (
            reviewer_id not in TRUSTED_SIGNING_REVIEWERS
            or reviewer.get("login") != TRUSTED_SIGNING_REVIEWERS[reviewer_id]
            or reviewer.get("type") != "User"
        ):
            reason = R_NOT_ENROLLED
        elif reviewer_id == author_id:
            reason = R_IS_AUTHOR
        elif reviewer_id in commit_actors:
            reason = R_AUTHORED_COMMITS
        elif not content_bound(review.get("commit_id")):
            reason = R_NOT_CONTENT_BOUND
        else:
            approvals.append(
                {
                    "review_id": review["id"],
                    "reviewer_id": reviewer_id,
                    "commit_id": review["commit_id"],
                }
            )
            continue
        rejected.append(
            {"review_id": review["id"], "reviewer_id": reviewer_id, "reason": reason}
        )
    if not approvals:
        evidence["rejected_approvals"] = rejected
        reasons = {item["reason"] for item in rejected}
        raise _Refusal(
            R_NO_APPROVAL
            if not rejected
            else reasons.pop()
            if len(reasons) == 1
            else R_NO_COUNTING_APPROVAL,
            "no enrolled, independent approval is bound to the head content",
        )
    evidence["approvals"] = approvals
    evidence["review_id"] = approvals[0]["review_id"]
    evidence["reviewer_id"] = approvals[0]["reviewer_id"]
    evidence["paths"] = sorted(delta)
    with _refuse_as(R_CI):
        ci_state = _require_green_ci(read, root, head, number)
    with _refuse_as(R_CHANGED):
        after = _pull_request(read(pr_path), "PR recheck")
        if (
            _pr_identity(after, target) != identity
            or after.get("draft") is not False
            or _main_tip(read, root) != base
            or _pages(read, pr_path + "/reviews") != reviews
        ):
            raise AdmissionError("PR, main or reviews changed during evaluation")
        if _require_green_ci(read, root, head, number) != ci_state:
            raise AdmissionError("required CI changed during evaluation")
    return Verdict(PASS, R_CONTROL_PLANE_PASS, "", evidence)


def _manifest_module(manifest_path: str) -> str | None:
    """The primary module a manifest position stands for, in either layout."""
    prefix = _manifest_area(manifest_path)
    if prefix in (None, "leaf") or not manifest_path.endswith(".json"):
        return None
    relative = manifest_path[len(prefix) + len(MANIFEST_PREFIX) :]
    return prefix + relative.removesuffix(".json") + ".yaml"


def _earlier_lane_refusal(
    delta: dict[str, str],
    jurisdictions: frozenset[str],
    manifests: dict[str, dict],
    sha256_at_head: Callable[[str], str],
) -> tuple[str, str] | None:
    """Why an earlier-schema lane does not claim the whole delta, or None.

    The lane holds only module files and their manifests. Each manifest sits
    at the position of one module of a base jurisdiction. Each changed module
    file is listed, with the sha256 of its head bytes, by the manifest at its
    own canonical position (a companion ``.test.yaml`` belongs to its
    primary). A removed file needs the listing only. Each manifest lists at
    least one changed module file, so an empty or unrelated listing has no lane.
    """
    owners = {}
    used = set()
    for manifest_path in manifests:
        module = _manifest_module(manifest_path)
        if module is None or not _is_module_path(module, jurisdictions):
            return R_NO_LANE, "manifest is not at a module position: " + manifest_path
        owners.setdefault(module, []).append(manifest_path)
    for path in sorted(set(delta) - set(manifests)):
        if not _is_module_path(path, jurisdictions):
            return R_NO_LANE, "not a RuleSpec module file or manifest: " + path
        primary = (
            path.removesuffix(".test.yaml") + ".yaml"
            if path.endswith(".test.yaml")
            else path
        )
        listed = False
        for manifest_path in owners.get(primary, ()):
            applied = manifests[manifest_path].get("applied_files")
            prefix = _manifest_area(manifest_path)
            for item in applied if isinstance(applied, list) else ():
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    continue
                if prefix + item["path"] != path:
                    continue
                if delta[path] == "removed" or item.get("sha256") == sha256_at_head(
                    path
                ):
                    listed = True
                    used.add(manifest_path)
        if not listed:
            return (
                R_CONTENT_NOT_COVERED,
                "module file is not listed with its digest by its own manifest: "
                + path,
            )
    for manifest_path in sorted(set(manifests) - used):
        return (
            R_CONTENT_NOT_COVERED,
            "manifest lists no changed module file: " + manifest_path,
        )
    return None


def evaluate(
    repository: str, pr: int, *, fetch: Callable[[str], object] = github_json
) -> Verdict:
    """Evaluate one pull request of ``TheAxiomFoundation/<repository>``.

    ``repository`` is a short name: ``rulespec-us``, ``rulespec-us-tn``.
    Never raises.
    """
    evidence: dict = {"pull_request": pr}
    try:
        return _evaluate(repository, pr, _reader(fetch), evidence)
    except _Refusal as refusal:
        if refusal.unread:
            evidence[EVIDENCE_INCOMPLETE_READ] = True
        return Verdict(FAIL, refusal.reason, refusal.detail, evidence)
    except Exception as exc:  # fail closed on anything unforeseen
        evidence[EVIDENCE_INCOMPLETE_READ] = True
        return Verdict(FAIL, R_EVALUATION_ERROR, type(exc).__name__, evidence)


def _commit_tree(read: Callable[[str], object], root: str, sha: str) -> str:
    """The tree id of one commit, from the commit object GitHub returns."""
    commit = _fields(read(f"{root}/git/commits/{sha}"), "commit", "sha", "tree")
    tree = _fields(commit["tree"], "commit tree", "sha")["sha"]
    if (
        commit.get("sha") != sha
        or not isinstance(tree, str)
        or not _SHA.fullmatch(tree)
    ):
        raise _Unread("commit object does not name itself and one tree")
    return tree


def evaluate_merge_group(
    repository: str,
    group_head: str,
    group_base: str,
    pr: int,
    *,
    fetch: Callable[[str], object] = github_json,
) -> Verdict:
    """Evaluate a merge group that holds exactly the pull request ``pr``.

    ``group_head`` is the commit the merge queue built (``G``) and
    ``group_base`` the commit it built it on (``Bq``), both from the
    ``merge_group`` event. The verdict is the verdict of ``evaluate`` for
    ``pr``, and it is ``pass`` or ``not_applicable`` only when that verdict
    covers the whole content of the group:

    1. ``evaluate(repository, pr)`` judges head ``H`` against the live
       ``main`` tip ``B`` and does not fail.
    2. ``Bq`` equals ``B``: the group was built on the base that was judged.
    3. The trees of ``G`` and ``H`` are the same Git tree. ``H`` is strictly
       ahead of ``B`` (step 1 of ``evaluate``), so a merge, squash or rebase
       of ``H`` onto ``B`` yields the tree of ``H``. Equal trees therefore
       bind every byte of the group to the judged pull request. A group
       whose further pull requests change the tree, or that is built on
       another base, is refused.
    4. ``G`` is strictly ahead of ``Bq``.
    5. ``main`` is still at ``B`` after those reads.

    What this binds is the CONTENT of the group, not its membership. The
    evaluator reads the tree of ``G`` and no parent of it, so it does not
    know how many pull requests the queue put into the group. A group that
    also holds a pull request which adds nothing to the tree of ``H`` (its
    changes are already in ``H``) has the judged base and the judged tree and
    is not refused; that pull request then merges with no verdict of its
    own, and with no content of its own. To keep "one group, one judged pull
    request" true, the merge queue must be configured with a group size of
    one; activation requires that setting and does not rely on this function
    for it (review of head 979124f10).

    Never raises. Any read error, and any ``fail`` of step 1, gives ``fail``.
    A ``fail`` from a read that was not whole carries the incomplete-read
    mark, as for ``evaluate``.
    """
    evidence: dict = {
        "pull_request": pr,
        "merge_group": {"head": group_head, "base": group_base},
    }
    try:
        return _evaluate_merge_group(
            repository, group_head, group_base, pr, fetch, evidence
        )
    except _Refusal as refusal:
        if refusal.unread:
            evidence[EVIDENCE_INCOMPLETE_READ] = True
        return Verdict(FAIL, refusal.reason, refusal.detail, evidence)
    except Exception as exc:  # fail closed on anything unforeseen
        evidence[EVIDENCE_INCOMPLETE_READ] = True
        return Verdict(FAIL, R_EVALUATION_ERROR, type(exc).__name__, evidence)


def _evaluate_merge_group(name, group_head, group_base, number, fetch, evidence):
    for sha in (group_head, group_base):
        if not isinstance(sha, str) or _SHA.fullmatch(sha) is None:
            raise _Refusal(R_INVALID_REQUEST, "merge group commits are not exact")
    judged = evaluate(name, number, fetch=fetch)
    evidence.update(judged.evidence)
    if judged.verdict not in (PASS, NOT_APPLICABLE):
        # ``fail``, and anything that is not a known verdict.
        return Verdict(FAIL, judged.reason, judged.detail, evidence)
    head, base = judged.evidence.get("head"), judged.evidence.get("base")
    for sha in (head, base):
        if not isinstance(sha, str) or _SHA.fullmatch(sha) is None:
            raise _Refusal(R_EVALUATION_ERROR, "the verdict names no head or base")
    if group_base != base:
        raise _Refusal(
            R_MERGE_GROUP_BASE,
            "the merge group is not built on the main tip that was judged",
        )
    # ``evaluate`` accepted ``name``; it is a short RuleSpec repository name.
    read = _reader(fetch)
    root = f"/repos/{ORGANISATION}/{name}"
    with _refuse_as(R_MERGE_GROUP_TREE):
        group_tree = _commit_tree(read, root, group_head)
        if group_tree != _commit_tree(read, root, head):
            raise AdmissionError(
                "the merge group tree is not the tree of the judged head"
            )
    evidence["merge_group"] = evidence["merge_group"] | {"tree": group_tree}
    with _refuse_as(R_MERGE_GROUP_ANCESTRY):
        if group_head == base or not _is_ancestor(read, root, base, group_head):
            raise AdmissionError("the merge group is not ahead of its base")
    with _refuse_as(R_CHANGED):
        if _main_tip(read, root) != base:
            raise AdmissionError("main moved during the merge group evaluation")
    return Verdict(judged.verdict, judged.reason, judged.detail, evidence)


def _evaluate(name, number, read, evidence) -> Verdict:
    match = _REPOSITORY.fullmatch(name) if isinstance(name, str) else None
    if match is None or not _strict_int(number):
        raise _Refusal(R_INVALID_REQUEST, "invalid repository or pull request number")
    repository = f"{ORGANISATION}/{name}"
    root = "/repos/" + repository
    pr_path = f"{root}/pulls/{number}"
    evidence["repository"] = repository

    # 1. PR identity: open, unmerged, same-repository head, base ``main``,
    # strictly ahead of the live ``main`` tip.
    with _refuse_as(R_PR_IDENTITY):
        before = _pull_request(read(pr_path), "PR")
        pr_head = before["head"]
        head, branch = pr_head.get("sha"), pr_head.get("ref")
        if (
            not isinstance(head, str)
            or not _SHA.fullmatch(head)
            or not isinstance(branch, str)
            or not branch
        ):
            raise _Unread("PR head is not an exact commit on a branch")
        # (``head.repo`` is present and null when the fork was deleted: that
        # is a decision. An absent ``repo`` key is an incomplete read.)
        if not _strict_int(before["user"]["id"]):
            raise _Unread("PR author lacks a numeric identity")
        target = _Target(number, head, branch, repository)
        identity = _pr_identity(before, target)
        author_id = identity[1]
    evidence["head"] = head
    with _refuse_as(R_BASE_NOT_CURRENT):
        base = _main_tip(read, root)
        evidence["base"] = base
        comparison = _fields(
            read(f"{root}/compare/{base}...{head}"),
            "ancestry",
            "status",
            "merge_base_commit",
        )
        if (
            comparison["status"] != "ahead"
            or _fields(comparison["merge_base_commit"], "merge base", "sha")["sha"]
            != base
        ):
            raise AdmissionError("head must descend from the current main tip")

    # 2. Complete delta, from two complete trees.
    with _refuse_as(R_DELTA_INCOMPLETE):
        base_tree = _object(read(f"{root}/git/trees/{base}?recursive=1"), "base tree")
        head_tree = _object(read(f"{root}/git/trees/{head}?recursive=1"), "head tree")
        base_leaves = _leaf_entries(base_tree)
        head_leaves = _leaf_entries(head_tree)
    delta = _delta(base_leaves, head_leaves)

    # 3. Applicability, from paths and modes only. The guard stands aside
    # when the whole delta is on the allowlist; otherwise one lane must claim
    # the whole delta.
    for path, entry in head_leaves.items():
        if path in delta and (entry["type"], entry["mode"]) != _REGULAR:
            raise _Refusal(R_GUARDED_LEAF, path)
    guarded = sorted(
        path
        for path in delta
        if not _is_unguarded(path)
        or (INFRASTRUCTURE_LANE_ENABLED is True and path in LANE_GUARDED_ROOT_FILES)
    )
    if not guarded:
        return Verdict(
            NOT_APPLICABLE,
            R_NO_GUARDED_CONTENT,
            "every changed path is on the allowlist of unvalidated locations",
            evidence,
        )
    if INFRASTRUCTURE_LANE_ENABLED is True:
        # Proposal, off. Only the guarded paths are classified; allowlisted
        # paths were set aside above and ride along. Every guarded path must
        # be infrastructure or control plane; one content or unknown path
        # leaves the pull request to the lanes below, which refuse a mixed
        # delta. One control-plane path puts the whole delta, the allowlisted
        # paths too, under the approval. A changed leaf that is not a regular
        # 100644 file was refused above, so an executable tool has no lane
        # here either.
        jurisdictions = _base_jurisdictions(base_leaves)
        classes = {classify_path(path, jurisdictions) for path in guarded}
        if PATH_CONTENT in classes and any(
            _LEGACY_REPLACEMENT_RECEIPT.fullmatch(path) for path in guarded
        ):
            # A known atomic shape with no lane (design, "Known shapes
            # without a lane"). Named so that it is not read as "split it".
            raise _Refusal(
                R_SIGNED_BACKFILL,
                "signed backfill: content together with a legacy-replacement "
                "receipt has no lane",
            )
        if classes <= {PATH_INFRASTRUCTURE, PATH_CONTROL_PLANE}:
            if PATH_CONTROL_PLANE in classes:
                return _control_plane_verdict(
                    read,
                    root,
                    pr_path,
                    before,
                    target,
                    identity,
                    base,
                    head,
                    base_leaves,
                    head_leaves,
                    delta,
                    evidence,
                )
            return Verdict(
                NOT_APPLICABLE,
                R_INFRASTRUCTURE,
                "infrastructure only: no RuleSpec content, no manifest and no "
                "control-plane file; the pull request keeps the controls it "
                "has today",
                evidence,
            )
    manifests = [path for path in guarded if _manifest_area(path) not in (None, "leaf")]
    if not manifests:
        raise _Refusal(R_NO_LANE, "guarded paths change with no apply manifest")
    if any(delta[path] == "removed" for path in manifests):
        raise _Refusal(R_MANIFEST_REMOVED, "an apply manifest is removed")
    if len(manifests) > MAX_MANIFEST_BLOBS:
        raise _Refusal(R_TOO_MANY_MANIFESTS, "changed manifests exceed the read bound")
    parsed = {}
    for path in manifests:
        raw = _blob(read, root, head_leaves[path]["sha"])
        parsed[path] = (raw, _parse_json_object(raw))
    labels = [payload.get("schema_version") for _raw, payload in parsed.values()]
    if not all(
        isinstance(label, str)
        and label in EARLIER_MANIFEST_SCHEMAS | {MANIFEST_SCHEMA_V6}
        for label in labels
    ):
        raise _Refusal(R_UNKNOWN_SCHEMA, "a changed manifest has an unknown schema")
    schemas = set(labels)
    if MANIFEST_SCHEMA_V6 not in schemas:
        # The earlier lane. Its label is not trusted: the lane claims only
        # module files and manifests, so the pull request cannot have changed
        # the workflow files or the toolchain pin, and the required check
        # must be green from this pull request's own run. That run verifies
        # the manifests' signatures; this guard does not.
        refusal = _earlier_lane_refusal(
            delta,
            _base_jurisdictions(base_leaves),
            {path: payload for path, (_raw, payload) in parsed.items()},
            lambda path: hashlib.sha256(
                _blob(read, root, head_leaves[path]["sha"])
            ).hexdigest(),
        )
        if refusal is not None:
            raise _Refusal(*refusal)
        with _refuse_as(R_CI):
            ci_state = _require_green_ci(read, root, head, number)
        with _refuse_as(R_CHANGED):
            after = _pull_request(read(pr_path), "PR recheck")
            if _pr_identity(after, target) != identity or _main_tip(read, root) != base:
                raise AdmissionError("PR or main changed during evaluation")
            if _require_green_ci(read, root, head, number) != ci_state:
                raise AdmissionError("required CI changed during evaluation")
        return Verdict(
            NOT_APPLICABLE,
            R_EARLIER_LANE,
            "an earlier lane: module files and manifests only, required check "
            "green from this PR's run; the signature is verified by that run",
            evidence,
        )
    if len(schemas) != 1:
        raise _Refusal(R_MIXED_SCHEMAS, "v6 and earlier manifests in one PR")
    if len(parsed) != 1:
        raise _Refusal(R_MULTIPLE_V6, "exactly one v6 manifest is allowed per PR")
    if not is_promotion_repository(repository):
        raise _Refusal(
            R_UNSUPPORTED_REPOSITORY,
            "the promotion lane publishes only to rulespec-<country>",
        )
    country = match.group(1)
    if before.get("draft") is not False:
        raise _Refusal(R_PR_DRAFT, "a draft pull request has no merge verdict")

    # 4. Scope and canonical paths: the delta is exactly one new unit.
    ((manifest_path, (manifest_raw, payload)),) = parsed.items()
    with _refuse_as(R_DELTA_DISAGREES):
        files = _pages(read, pr_path + "/files")
        if before.get("changed_files") != len(files):
            raise AdmissionError("PR file count differs from its file list")
        _require_immutable_delta(base_tree, head_tree, files, comparison)
    manifest = _parse_manifest(
        payload, repository=repository, number=number, author_id=author_id
    )
    evidence["dispatcher_id"] = manifest.dispatcher_id
    evidence["run_id"] = manifest.run_id
    evidence["candidate_head"] = manifest.candidate_head
    try:
        primary = str(citation_rulespec_path(manifest.citation))
        selector = PromotionSelector(
            country,
            number,
            head,
            manifest.citation,
            primary,
            branch,
            manifest.dispatcher_login,
            manifest.run_id,
        )
    except Exception as exc:
        raise _Refusal(R_CITATION, type(exc).__name__) from exc
    companion = selector.companion
    if manifest_path != MANIFEST_PREFIX + primary.removesuffix(".yaml") + ".json":
        raise _Refusal(R_MANIFEST_PATH, manifest_path)
    unit = (primary, companion, manifest_path)
    evidence["paths"] = {
        "primary": primary,
        "companion": companion,
        "manifest": manifest_path,
    }
    if set(delta) != set(unit):
        raise _Refusal(
            R_SCOPE_PATHS,
            "delta is not exactly the primary, companion and manifest",
        )
    if any(delta[path] != "added" for path in unit):
        raise _Refusal(R_SCOPE_NOT_NEW, "promotion paths already exist on main")
    digests = {
        primary: hashlib.sha256(
            _blob(read, root, head_leaves[primary]["sha"])
        ).hexdigest(),
        companion: hashlib.sha256(
            _blob(read, root, head_leaves[companion]["sha"])
        ).hexdigest(),
    }
    evidence["primary_sha256"] = digests[primary]
    evidence["companion_sha256"] = digests[companion]
    evidence["manifest_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
    if manifest.applied != digests:
        raise _Refusal(
            R_APPLIED_FILES, "manifest applied_files differ from the head blobs"
        )

    # The PR's commits: the candidate the manifest names, and who wrote them.
    with _refuse_as(R_COMMITS):
        commits = _pages(read, pr_path + "/commits")
        commit_shas = _commit_shas(commits)
        if before.get("commits") != len(commits) or head not in commit_shas:
            raise AdmissionError("PR commit list is incomplete")
        commit_actors: set[int] = set()
        for commit in commits:
            commit_actors |= _actor_ids(commit)

    def entries_at(commit, label):
        return _leaf_entries(
            _object(read(f"{root}/git/trees/{commit}?recursive=1"), label)
        )

    def same_blobs(leaves, paths):
        return all(
            path in leaves
            and (leaves[path]["type"], leaves[path]["mode"], leaves[path]["sha"])
            == (
                head_leaves[path]["type"],
                head_leaves[path]["mode"],
                head_leaves[path]["sha"],
            )
            for path in paths
        )

    # The candidate the signer validated is a commit of this PR that carries
    # the head's primary and companion, cut from an ancestor of this base.
    with _refuse_as(R_MANIFEST_CANDIDATE):
        if (
            manifest.candidate_head not in commit_shas
            or not same_blobs(
                entries_at(manifest.candidate_head, "candidate tree"),
                (primary, companion),
            )
            or not _is_ancestor(read, root, manifest.candidate_base, base)
        ):
            raise AdmissionError(
                "manifest candidate is not a commit of this PR with the head content"
            )

    # 6 (first half). The signing run and the dispatcher it authenticates.
    with _refuse_as(R_RUN):
        signing_run = _signing_run(read, manifest.run_id)
        run_actor_id, trigger_id, trigger_login = signing_run[:3]
    if (
        trigger_id != manifest.dispatcher_id
        or trigger_login != manifest.dispatcher_login
    ):
        raise _Refusal(
            R_DISPATCHER_MISMATCH, "manifest dispatcher is not the run's actor"
        )
    if (
        manifest.dispatcher_id not in TRUSTED_SIGNING_REVIEWERS
        or TRUSTED_SIGNING_REVIEWERS[manifest.dispatcher_id] != trigger_login
    ):
        raise _Refusal(R_DISPATCHER_NOT_ENROLLED, "dispatcher is not enrolled")
    dispatchers = {manifest.dispatcher_id, run_actor_id, trigger_id}

    # 5 and 7 (reviews). Effective reviews; a blocking review refuses.
    with _refuse_as(R_REVIEWS):
        reviews = _pages(read, pr_path + "/reviews")
        effective = _effective_reviews(reviews)
    for reviewer_id, review in effective.items():
        if review["state"] == "CHANGES_REQUESTED" and (
            reviewer_id in TRUSTED_SIGNING_REVIEWERS
            or review.get("author_association") in BLOCKING_ASSOCIATIONS
            or not isinstance(review.get("author_association"), str)
        ):
            raise _Refusal(R_CHANGES_REQUESTED, f"review {review['id']}")

    # 5 and 6. A counting approval is enrolled, independent and content-bound.
    def content_bound(commit):
        if not isinstance(commit, str) or commit not in commit_shas:
            return False
        if commit == head:
            return True
        with _refuse_as(R_DELTA_INCOMPLETE):
            ancestry = _object(read(f"{root}/compare/{base}...{commit}"), "ancestry")
            fork = _object(ancestry.get("merge_base_commit"), "merge base").get("sha")
            if not isinstance(fork, str) or not _SHA.fullmatch(fork):
                raise AdmissionError("approved commit has no merge base with main")
            approved = entries_at(commit, "approved tree")
            scope = set(_delta(entries_at(fork, "fork tree"), approved))
        return scope == set(unit) and same_blobs(approved, unit)

    approvals, rejected = [], []
    for reviewer_id in sorted(effective):
        review = effective[reviewer_id]
        if review["state"] != "APPROVED":
            continue
        reviewer = review["user"]
        if (
            reviewer_id not in TRUSTED_SIGNING_REVIEWERS
            or reviewer.get("login") != TRUSTED_SIGNING_REVIEWERS[reviewer_id]
            or reviewer.get("type") != "User"
        ):
            reason = R_NOT_ENROLLED
        elif reviewer_id == author_id:
            reason = R_IS_AUTHOR
        elif reviewer_id in dispatchers:
            reason = R_IS_DISPATCHER
        elif reviewer_id in commit_actors:
            reason = R_AUTHORED_COMMITS
        elif not content_bound(review.get("commit_id")):
            reason = R_NOT_CONTENT_BOUND
        else:
            approvals.append(
                {
                    "review_id": review["id"],
                    "reviewer_id": reviewer_id,
                    "commit_id": review["commit_id"],
                }
            )
            continue
        rejected.append(
            {"review_id": review["id"], "reviewer_id": reviewer_id, "reason": reason}
        )
    if not approvals:
        evidence["rejected_approvals"] = rejected
        reasons = {item["reason"] for item in rejected}
        raise _Refusal(
            R_NO_APPROVAL
            if not rejected
            else reasons.pop()
            if len(reasons) == 1
            else R_NO_COUNTING_APPROVAL,
            "no enrolled, independent approval is bound to the head content",
        )
    evidence["approvals"] = approvals
    evidence["review_id"] = approvals[0]["review_id"]
    evidence["reviewer_id"] = approvals[0]["reviewer_id"]

    # 7. Current-head CI from this PR's pull_request run.
    with _refuse_as(R_CI):
        ci_state = _require_green_ci(read, root, head, number)

    # 8. Re-read the mutable state; any movement refuses this evaluation.
    with _refuse_as(R_CHANGED):
        after = _pull_request(read(pr_path), "PR recheck")
        if (
            _pr_identity(after, target) != identity
            or after.get("draft") is not False
            or _main_tip(read, root) != base
            or _pages(read, pr_path + "/reviews") != reviews
        ):
            raise AdmissionError("PR, main or reviews changed during evaluation")
        if _signing_run(read, manifest.run_id) != signing_run:
            raise AdmissionError("signing run changed during evaluation")
        if _require_green_ci(read, root, head, number) != ci_state:
            raise AdmissionError("required CI changed during evaluation")
    return Verdict(PASS, R_PASS, "", evidence)


def command(args) -> int:
    """Print one verdict as one JSON line.

    Exit 0 for pass, 1 for fail, 3 for not_applicable. (2 is a usage error.)
    """
    verdict = evaluate(args.repository, args.pr, fetch=github_json)
    print(json.dumps(verdict.as_dict(), sort_keys=True, separators=(",", ":")))
    return EXIT_CODES[verdict.verdict]
