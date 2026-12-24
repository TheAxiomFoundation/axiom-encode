"""Run binding of a reviewed same-path replacement (slice 5, inactive).

INACTIVE. Every public entry point refuses while the replacement lane
switches (``reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED`` and
``reviewed_replacement_receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED``) are not
both exactly ``True``. No environment variable, flag, input or setting turns
them.

``reviewed_replacement_admission.verify_replacement_candidate`` admits the
candidate pull request and its predecessor. It does not read the signing run,
its dispatcher or the reviews: its docstring leaves that to the wiring slice.
This module is that binding, built as the new-module lane
(``reviewed_pr_admission.verify_reviewed_pr``) builds it, from the same
helpers:

- the live protected run: ``workflow_dispatch`` of the signing workflow on
  ``main``, ``in_progress``, with the selector's run id and dispatcher;
- the admission basis in force (``OWNER_APPROVAL_REQUIRED``): the enrolled
  owner's dispatch, or an independent enrolled owner's approval of the exact
  head; an outstanding changes-requested review refuses under both;
- the candidate admission of ``verify_replacement_candidate``;
- the trusted review status of the exact candidate head
  (``_trusted_review_status``): exactly one ``axiom/candidate-review`` status
  by an enrolled publisher, ``success``, naming a replacement digest. The
  writer checks that digest against the review record and the binding;
- the pull request and its reviews read again at the end: a change during
  the reads refuses.

It also reads the dispatch request of a replacement (the generator evidence
and the behaviour-change record, ``replacement_request_problems``) and builds
the six members of the trusted runtime attestation key
``reviewed_replacement_admission`` that the writer
(``promote-reviewed-candidate --replace``) reads. The review binding of the
candidate pull request (``reviewed_replacement_review``) digests those two
members; the writer verifies it. Nothing here computes or edits a binding.

See ``docs/reviewed-pr-promotion.md``, "Reviewed replacement (inactive)".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Final, Mapping

from .reviewed_pr_admission import (
    _BASIS_EVIDENCE_FIELD,
    BASIS_OWNER_DISPATCH,
    AdmissionError,
    _admission_basis,
    _approved_reviews,
    _decisive_reviews,
    _enrolled_dispatcher,
    _forget_read_budget,
    _live_signing_run,
    _log_read_budget,
    _object,
    _pages,
    _pr_identity,
    _read_at_one_moment,
    _read_token_header,
    github_json,
)

SWITCHED_OFF: Final = "reviewed replacement run binding is switched off"
# v2: the admission holds the trusted review status of the head.
ADMISSION_SCHEMA: Final = "axiom-encode/live-reviewed-replacement-admission/v2"
SELECTOR_FILE_SCHEMA: Final = "axiom-encode/reviewed-replacement-selector/v1"
# The attestation key the writer reads, and its exact members.
ATTESTATION_KEY: Final = "reviewed_replacement_admission"
# The sixth, ``replacement_review_binding``, is optional for the writer (a
# local ``--require-review`` run has none); the hosted lane always requires a
# review record, so it always writes it.
ATTESTATION_MEMBERS: Final = frozenset(
    {
        "workflow_commit",
        "selector",
        "record",
        "generator",
        "behavior_change_record",
        "replacement_review_binding",
    }
)
# The attestation key of the whole run admission, for the publication recheck.
RUN_ATTESTATION_KEY: Final = "reviewed_replacement_run"
REQUEST_FIELDS: Final = frozenset(
    {"generator", "behavior_change_record", "review_binding"}
)
# ``reviewed_replacement_review.BINDING_SCHEMA``, repeated so that the wrapper
# parser stays free of the review module's imports (a test keeps them equal).
REVIEW_BINDING_SCHEMA: Final = "axiom-encode/replacement-review-binding/v1"
GENERATOR_FIELDS: Final = frozenset({"identity", "evidence_sha256"})
# The identity text the receipt admits (``reviewed_replacement_receipt``), and
# the identities of the central validator, which the receipt refuses as a
# generator.
_GENERATOR_IDENTITY = re.compile(r"[A-Za-z0-9._:/@+ -]{1,200}")
_VALIDATOR_IDENTITIES: Final = frozenset(
    {"axiom-encode", "axiom-encode promote-reviewed-candidate"}
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Digests that stand for no evidence: all zeros, and the digest of empty
# input. The generator evidence is a dispatcher claim that no step of the
# lane can verify against an encoder run (``docs/reviewed-pr-promotion.md``,
# "Generator evidence"); these two values are refused so that a placeholder
# is never signed as evidence. ``reviewed_replacement_receipt`` refuses the
# same set (a test keeps them equal).
PLACEHOLDER_EVIDENCE_SHA256: Final = frozenset(
    {
        "0" * 64,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    }
)
_SHA1 = re.compile(r"[0-9a-f]{40}")
_RUN_ID = re.compile(r"[1-9][0-9]{0,19}")
_ACTOR = re.compile(r"[A-Za-z0-9-]{1,39}")
MAX_SELECTOR_FILE_BYTES: Final = 600 * 1024
# The run admission member that holds the trusted review status of the head.
REVIEW_STATUS_FIELD: Final = "review_status"
REVIEW_STATUS_FIELDS: Final = frozenset({"creator_id", "creator_login", "description"})
# Reads of one trusted review status check: the first page of the status
# list of the head (a list longer than one page takes up to
# ``candidate_review_status.MAX_STATUS_PAGES``).
STATUS_READS: Final = 1
# Reads of one ``verify_replacement_candidate`` from GitHub without a pin
# cascade (the root provisioner's): PR, main, comparison, branch tip, one
# file page, two trees, up to four module blobs, up to three owner blobs and
# the PR recheck. Measured on the worst case by
# ``tests/test_reviewed_replacement_promotion.py``.
CANDIDATE_READS: Final = 15
# Live reads of one writer re-verification
# (``reviewed_replacement_admission.reverify_replacement_candidate``): the PR,
# main, the branch tip and the PR recheck. The objects named by id come from
# the writer's checkout. Equal to its ``LIVE_REREADS`` and measured by the
# same tests; repeated here so this module does not import the admission.
CANDIDATE_REREADS: Final = 4


def enabled() -> bool:
    """Both lane switches, read at call time; only exactly ``True`` counts.

    The receipt switch is read first: its module is light, and while it is
    off the admission module (and its import chain) is not imported at all.
    """
    from . import reviewed_replacement_receipt as receipt

    if receipt.enabled() is not True:
        return False
    from . import reviewed_replacement_admission as admission

    return admission.REVIEWED_REPLACEMENT_ENABLED is True


def _require_enabled() -> None:
    if not enabled():
        raise AdmissionError(SWITCHED_OFF)


def generator_problems(generator: object) -> list[str]:
    """What is wrong with the generator of a replacement request, or nothing.

    Exactly ``identity`` (the text form the receipt admits, never the
    central validator) and ``evidence_sha256`` (64 lowercase hex, never a
    placeholder digest, ``PLACEHOLDER_EVIDENCE_SHA256``). Both are the
    dispatcher's claim: the lane checks their form, binds them into the
    review binding and the receipt, and verifies them against nothing else.
    Pure: it reads no switch.
    """
    if (
        not isinstance(generator, dict)
        or set(generator) != GENERATOR_FIELDS
        or not isinstance(generator["identity"], str)
        or _GENERATOR_IDENTITY.fullmatch(generator["identity"]) is None
        or not isinstance(generator["evidence_sha256"], str)
        or _SHA256.fullmatch(generator["evidence_sha256"]) is None
    ):
        return [
            "replacement generator must be exactly identity and a 64-hex "
            "evidence_sha256"
        ]
    if generator["evidence_sha256"] in PLACEHOLDER_EVIDENCE_SHA256:
        return ["replacement generator evidence_sha256 is a placeholder digest"]
    if generator["identity"] in _VALIDATOR_IDENTITIES:
        return ["replacement generator names the central validator"]
    return []


def replacement_request_problems(value: object) -> list[str]:
    """What is wrong with the dispatch request of a replacement, or nothing.

    The request is the value of the promotion wrapper key ``replacement``:
    exactly ``generator`` (``generator_problems``), ``behavior_change_record``
    (an object or ``null``; its content is checked by ``replacement_check`` in
    the writer) and ``review_binding`` (the binding the local review step
    wrote, ``docs/reviewed-replacement-review-record.md``; only its form is
    checked here, the writer verifies it). Pure: it reads no switch.
    """
    if not isinstance(value, dict) or set(value) != REQUEST_FIELDS:
        return [
            "replacement request must hold exactly generator, "
            "behavior_change_record and review_binding"
        ]
    problems = generator_problems(value["generator"])
    record = value["behavior_change_record"]
    if record is not None and (not isinstance(record, dict) or not record):
        problems.append("replacement behavior_change_record must be an object or null")
    binding = value["review_binding"]
    if not isinstance(binding, dict) or binding.get("schema") != REVIEW_BINDING_SCHEMA:
        problems.append("replacement review_binding is not " + REVIEW_BINDING_SCHEMA)
    return problems


@dataclass(frozen=True)
class RunSelector:
    """One replacement candidate bound to one protected signing run."""

    country: str
    pr: int
    head: str
    citation: str
    rulespec_path: str
    branch: str
    actor: str
    run_id: str

    def __post_init__(self):
        # Switched off, no selector exists, so the admission module (imported
        # by ``replacement_selector``) is never imported.
        _require_enabled()
        # The candidate fields are checked by the admission's own selector.
        self.replacement_selector()
        if not isinstance(self.actor, str) or _ACTOR.fullmatch(self.actor) is None:
            raise AdmissionError("invalid dispatch actor")
        if not isinstance(self.run_id, str) or _RUN_ID.fullmatch(self.run_id) is None:
            raise AdmissionError("invalid protected workflow run ID")

    def replacement_selector(self):
        from .reviewed_replacement_admission import ReplacementSelector

        return ReplacementSelector(
            country=self.country,
            pr=self.pr,
            head=self.head,
            citation=self.citation,
            rulespec_path=self.rulespec_path,
            branch=self.branch,
        )

    @property
    def repository(self) -> str:
        return f"TheAxiomFoundation/rulespec-{self.country}"

    def payload(self) -> dict:
        return dict(self.__dict__)


def selector_from_payload(value: object) -> RunSelector:
    payload = _object(value, "replacement selector")
    if set(payload) != set(RunSelector.__dataclass_fields__):
        raise AdmissionError("replacement selector has unexpected fields")
    return RunSelector(**payload)


def selector_file_payload(selector: RunSelector, request: Mapping) -> dict:
    """The run-scoped file that crosses from the preflight to the provisioner."""
    _require_enabled()
    problems = replacement_request_problems(request)
    if problems:
        raise AdmissionError("; ".join(problems))
    return {
        "schema": SELECTOR_FILE_SCHEMA,
        "selector": selector.payload(),
        "request": dict(request),
    }


def read_selector_file(value: object) -> tuple[RunSelector, dict]:
    """The selector and the request of a selector file, or refuse."""
    _require_enabled()
    payload = _object(value, "replacement selector file")
    if (
        set(payload) != {"schema", "selector", "request"}
        or payload["schema"] != SELECTOR_FILE_SCHEMA
    ):
        raise AdmissionError("replacement selector file is not " + SELECTOR_FILE_SCHEMA)
    problems = replacement_request_problems(payload["request"])
    if problems:
        raise AdmissionError("; ".join(problems))
    return selector_from_payload(payload["selector"]), dict(payload["request"])


def reads_after_preflight() -> int:
    """Reads one replacement signing job still takes after its preflight.

    The root provisioner's admission (the run, the PR, the reviews twice,
    one candidate verification and the trusted review status, 4 + 15 + 1),
    the writer's two live re-verifications (each reads only the PR, main, the
    branch tip and the PR again: 2 x 4), the writer's run revalidation before
    it signs (four reads and the status), the publication recheck (four reads
    and the status) and the review record read (one): 39. The review record
    read sends the job's token, so 38 of them use the anonymous budget of the
    runner address (60 an hour).
    """
    return (
        (4 + CANDIDATE_READS + STATUS_READS)
        + 2 * CANDIDATE_REREADS
        + (4 + STATUS_READS)
        + (4 + STATUS_READS)
        + 1
    )


def verify_replacement_run(
    selector: RunSelector,
    *,
    fetch: Callable[[str], object] = github_json,
    may_wait_for_reset: bool = False,
    reserve_reads: int = 0,
    read_token: str | None = None,
) -> dict:
    """Bind one replacement candidate to the live signing run, or refuse.

    All reads of one pass describe one moment (``_read_at_one_moment``, as
    ``verify_reviewed_pr``): a pass in which any read slept is discarded.
    ``may_wait_for_reset``, ``reserve_reads`` and ``read_token`` are for the
    preflight only, with the meaning they have for ``verify_reviewed_pr``:
    with a token every read of the admission sends it, and a passed
    admission takes one more anonymous read of the run object whose budget
    headers alone decide whether the preflight waits for the reset.
    """
    _require_enabled()
    if not isinstance(selector, RunSelector):
        raise AdmissionError("replacement selector is not a run selector")
    reread_stale_run = may_wait_for_reset is True
    if read_token is None or read_token == "":

        def read_all() -> dict:
            return _verify_replacement_run_once(
                selector, fetch, reread_stale_run=reread_stale_run
            )

    else:
        _read_token_header(read_token)
        if fetch is not github_json:
            raise AdmissionError("a read token needs the default GitHub reader")

        def read_all() -> dict:
            admission = _verify_replacement_run_once(
                selector,
                lambda path: github_json(path, token=read_token),
                reread_stale_run=reread_stale_run,
            )
            if (
                may_wait_for_reset is True
                and type(reserve_reads) is int
                and reserve_reads > 0
            ):
                _forget_read_budget()
                github_json(
                    "/repos/TheAxiomFoundation/axiom-encode/actions/runs/"
                    + selector.run_id
                )
                _log_read_budget("replacement admission", "anonymous budget")
            return admission

    return _read_at_one_moment(
        read_all,
        "replacement decision",
        rerun_after_retries=True,
        restart_wait_seconds=0.0,
        may_wait_for_reset=may_wait_for_reset,
        reserve_reads=reserve_reads,
    )


def _verify_replacement_run_once(
    selector: RunSelector,
    fetch: Callable[[str], object],
    *,
    reread_stale_run: bool,
) -> dict:
    from .reviewed_replacement_admission import verify_replacement_candidate

    run = _live_signing_run(selector, fetch, reread_stale_run=reread_stale_run)
    basis = _admission_basis()
    dispatcher = (
        _enrolled_dispatcher(run, selector) if basis == BASIS_OWNER_DISPATCH else None
    )
    pr_path = f"/repos/{selector.repository}/pulls/{selector.pr}"
    before = _object(fetch(pr_path), "PR")
    base, author_id = _pr_identity(before, selector)
    reviews = _pages(fetch, pr_path + "/reviews")
    if basis == BASIS_OWNER_DISPATCH:
        _decisive_reviews(reviews)
        evidence: object = dispatcher
    else:
        evidence = _approved_reviews(reviews, selector, author_id)
    record = verify_replacement_candidate(selector.replacement_selector(), fetch=fetch)
    if not isinstance(record, dict) or record.get("base_commit") != base:
        raise AdmissionError("replacement admission names another base")
    review_status = _trusted_review_status(fetch, selector.repository, selector.head)
    _forget_read_budget()
    reviews_again = _pages(fetch, pr_path + "/reviews")
    _log_read_budget("replacement admission", "last")
    if reviews_again != reviews:
        raise AdmissionError("candidate reviews changed during admission")
    return {
        "schema": ADMISSION_SCHEMA,
        "workflow_commit": run["head_sha"],
        "selector": selector.payload(),
        "admission_basis": basis,
        _BASIS_EVIDENCE_FIELD[basis]: evidence,
        "record": record,
        REVIEW_STATUS_FIELD: review_status,
    }


def _trusted_review_status(
    fetch: Callable[[str], object], repository: str, head: str
) -> dict:
    """The one trusted review status of ``head``, or refuse.

    The LIST endpoint of the exact head commit, every page
    (``candidate_review_status.read_statuses``). A list that was not read to
    its end refuses. Statuses of the review context whose creator is not
    enrolled in ``auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS`` carry no
    weight. Exactly one trusted status (a second one, of any state, refuses),
    state ``success``, and a description of the replacement form. Whether
    the digest is the one of this review record and binding is the writer's
    check: the run binding does not read the record.
    """
    from . import candidate_review_status as crs

    statuses, complete = crs.read_statuses(fetch, repository, head)
    if complete is not True:
        raise AdmissionError(
            "the commit statuses of the candidate head were not completely read"
        )
    trusted = crs.trusted_review_statuses(statuses)
    if not trusted:
        raise AdmissionError(
            "no review status by an enrolled publisher on the candidate head"
        )
    if len(trusted) != 1:
        raise AdmissionError(
            "more than one review status by an enrolled publisher on the candidate head"
        )
    (status,) = trusted
    if status.state != "success":
        raise AdmissionError("the trusted review status is not success")
    result = {
        "creator_id": status.creator_id,
        "creator_login": status.creator_login,
        "description": status.description,
    }
    problems = review_status_problems(result)
    if problems:
        raise AdmissionError("; ".join(problems))
    return result


def review_status_problems(value: object) -> list[str]:
    """Shape problems of a recorded trusted review status (no switch read)."""
    from . import candidate_review_status as crs

    if not isinstance(value, dict) or set(value) != REVIEW_STATUS_FIELDS:
        return ["replacement run admission holds no trusted review status"]
    description = value["description"]
    prefix = crs.REPLACEMENT_DESCRIPTION_PREFIX
    if (
        type(value["creator_id"]) is not int
        or type(value["creator_login"]) is not str
        or type(description) is not str
        or not description.startswith(prefix)
        or _SHA256.fullmatch(description[len(prefix) :]) is None
    ):
        return ["the trusted review status does not name a replacement review digest"]
    return []


def admission_problems(admission: object) -> list[str]:
    """Shape problems of one run admission, or nothing (no switch read)."""
    if not isinstance(admission, dict):
        return ["replacement run admission is not an object"]
    basis = admission.get("admission_basis")
    if not isinstance(basis, str) or basis not in _BASIS_EVIDENCE_FIELD:
        return ["replacement run admission has an unknown basis"]
    if (
        set(admission)
        != {
            "schema",
            "workflow_commit",
            "selector",
            "admission_basis",
            _BASIS_EVIDENCE_FIELD[basis],
            "record",
            REVIEW_STATUS_FIELD,
        }
        or admission.get("schema") != ADMISSION_SCHEMA
    ):
        return ["replacement run admission is not " + ADMISSION_SCHEMA]
    problems = review_status_problems(admission[REVIEW_STATUS_FIELD])
    if (
        not isinstance(admission["workflow_commit"], str)
        or _SHA1.fullmatch(admission["workflow_commit"]) is None
    ):
        problems.append("replacement run admission workflow commit is not a SHA")
    if not isinstance(admission["record"], dict):
        problems.append("replacement run admission record is not an object")
    return problems


def attestation_member(admission: Mapping, request: Mapping) -> dict:
    """The six members of ``reviewed_replacement_admission``, or refuse.

    ``workflow_commit``, ``selector`` (with ``actor`` and ``run_id``) and
    ``record`` come from the run admission; ``generator``,
    ``behavior_change_record`` and ``replacement_review_binding`` from the
    dispatch request.
    """
    _require_enabled()
    problems = admission_problems(admission) + replacement_request_problems(request)
    if problems:
        raise AdmissionError("; ".join(problems))
    selector = selector_from_payload(admission["selector"])
    record = admission["record"]
    if (
        record.get("candidate_commit") != selector.head
        or record.get("rulespec_path") != selector.rulespec_path
        or record.get("citation") != selector.citation
        or record.get("pr") != selector.pr
        or record.get("repository") != selector.repository
    ):
        raise AdmissionError("replacement admission record differs from its selector")
    return {
        "workflow_commit": admission["workflow_commit"],
        "selector": selector.payload(),
        "record": record,
        "generator": dict(request["generator"]),
        "behavior_change_record": request["behavior_change_record"],
        "replacement_review_binding": dict(request["review_binding"]),
    }


def revalidate_replacement_run(
    expected: object, *, fetch: Callable[[str], object] = github_json
) -> dict:
    """Recheck the mutable authorization of a provisioned run admission.

    The run is still in progress at the same commit with the same
    dispatcher, the pull request still has the admitted head and base, main
    is still that base, the reviews give the same decision, and the head
    still has exactly the one trusted review status that was admitted. The
    head and base are Git objects the provisioner read in full; they are not
    read again.
    """
    _require_enabled()
    return _read_at_one_moment(
        lambda: _revalidate_once(expected, fetch),
        "replacement revalidation",
        rerun_after_retries=True,
    )


def _revalidate_once(expected: object, fetch: Callable[[str], object]) -> dict:
    problems = admission_problems(expected)
    if problems:
        raise AdmissionError("; ".join(problems))
    assert isinstance(expected, dict)
    basis = expected["admission_basis"]
    if basis != _admission_basis():
        raise AdmissionError("admission basis is not the policy in force")
    selector = selector_from_payload(expected["selector"])
    _forget_read_budget()
    run = _object(
        fetch(f"/repos/TheAxiomFoundation/axiom-encode/actions/runs/{selector.run_id}"),
        "protected run",
    )
    _log_read_budget("replacement revalidation", "first")
    if (
        run.get("status") != "in_progress"
        or run.get("head_sha") != expected["workflow_commit"]
        or _object(run.get("triggering_actor"), "triggering actor").get("login")
        != selector.actor
    ):
        raise AdmissionError("protected run changed after provisioning")
    if (
        basis == BASIS_OWNER_DISPATCH
        and _enrolled_dispatcher(run, selector) != expected["dispatcher"]
    ):
        raise AdmissionError("dispatching owner changed after provisioning")
    root = "/repos/" + selector.repository
    pr_path = f"{root}/pulls/{selector.pr}"
    base, author_id = _pr_identity(_object(fetch(pr_path), "PR"), selector)
    main = _object(fetch(root + "/git/ref/heads/main"), "main ref")
    # GitHub keeps every status and edits none: still exactly one trusted
    # status, equal to the admitted one, is the same status.
    if (
        _trusted_review_status(fetch, selector.repository, selector.head)
        != expected[REVIEW_STATUS_FIELD]
    ):
        raise AdmissionError(
            "the trusted review status differs from the provisioned admission"
        )
    _forget_read_budget()
    reviews = _pages(fetch, pr_path + "/reviews")
    _log_read_budget("replacement revalidation", "last")
    if basis == BASIS_OWNER_DISPATCH:
        _decisive_reviews(reviews)
        unchanged = True
    else:
        unchanged = (
            _approved_reviews(reviews, selector, author_id) == expected["approvals"]
        )
    if (
        base != expected["record"].get("base_commit")
        or _object(main.get("object"), "main object").get("sha") != base
        or not unchanged
    ):
        raise AdmissionError(
            "live approval or candidate differs from provisioned replacement admission"
        )
    return expected
