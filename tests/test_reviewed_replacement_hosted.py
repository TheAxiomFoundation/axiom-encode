"""The hosted slice of a reviewed replacement (slice 5, inactive).

The dispatch key, the run binding, the trusted runtime attestation members,
the provisioner and the workflow wiring of ``promote-reviewed-candidate
--replace``. Every test that needs the lane on replaces the two switch
constants inside the test; the shipped admission switch stays ``False`` and a
test here proves that each entry point refuses while it is.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_status as review_status
from axiom_encode import cli, runtime_attestation
from axiom_encode import prepare_signed_backfill as helper
from axiom_encode import reviewed_pr_admission as pr_admission
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_run as run_binding
from axiom_encode.cli import APPLIED_ENCODING_MANIFEST_SCHEMA
from scripts import provision_verification_supervisor as provisioner
from tests.environment_assertions import Names, hides_environment, unset_variable

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/targeted-signed-reencode.yml"
CITATION = "us/statute/7/2017/a"
PRIMARY = "us/statutes/7/2017/a.yaml"
COMPANION = "us/statutes/7/2017/a.test.yaml"
CANONICAL_OWNER = ".axiom/encoding-manifests/us/statutes/7/2017/a.json"
JURISDICTION_OWNER = "us/.axiom/encoding-manifests/statutes/7/2017/a.json"
HEAD = "c" * 40
BASE = "b" * 40
WORKFLOW_COMMIT = "e" * 40
RUN_ID = "12345"
ACTOR = "PavelMakarchuk"
ACTOR_ID = 110687043
REPOSITORY = "TheAxiomFoundation/rulespec-us"
GENERATOR = {"identity": "codex:gpt-5", "evidence_sha256": "3" * 64}
BINDING = {"schema": "axiom-encode/replacement-review-binding/v1", "digest": "7" * 64}
REQUEST = {
    "generator": GENERATOR,
    "behavior_change_record": None,
    "review_binding": BINDING,
}
# The enrolled review publisher of these tests (nobody is enrolled on main)
# and the replacement digest its status names.
PUBLISHER_ID = 424242
PUBLISHER = "review-machine"
STATUS_DESCRIPTION = review_status.REPLACEMENT_DESCRIPTION_PREFIX + "8" * 64
STATUS_PATH = f"/repos/{REPOSITORY}/commits/{HEAD}/statuses?per_page=100&page=1"


def trusted_status(**changes) -> dict:
    """One commit status as the LIST endpoint returns it."""
    return {
        "context": gate.REVIEW_STATUS_CONTEXT,
        "state": "success",
        "description": STATUS_DESCRIPTION,
        "creator": {"id": PUBLISHER_ID, "login": PUBLISHER, "type": "User"},
        **changes,
    }


def admitted_status() -> dict:
    return {
        "creator_id": PUBLISHER_ID,
        "creator_login": PUBLISHER,
        "description": STATUS_DESCRIPTION,
    }


@pytest.fixture
def lane_on(monkeypatch):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})


def selector(**changes) -> run_binding.RunSelector:
    fields = {
        "country": "us",
        "pr": 42,
        "head": HEAD,
        "citation": CITATION,
        "rulespec_path": PRIMARY,
        "branch": "codex/candidate",
        "actor": ACTOR,
        "run_id": RUN_ID,
        **changes,
    }
    return run_binding.RunSelector(**fields)


def record(**changes) -> dict:
    return {
        "schema": admission.RECORD_SCHEMA,
        "repository": REPOSITORY,
        "pr": 42,
        "base_commit": BASE,
        "candidate_commit": HEAD,
        "citation": CITATION,
        "rulespec_path": PRIMARY,
        "primary": {"old_sha256": "1" * 64, "new_sha256": "2" * 64},
        "companion": {"old_sha256": "4" * 64, "new_sha256": "5" * 64},
        "predecessor": {
            "base_commit": BASE,
            "primary_sha256": "1" * 64,
            "companion_sha256": "4" * 64,
            "owners": [],
            "ignored_at_position": [],
        },
        "authorizes_signing": False,
        **changes,
    }


class FakeGitHub:
    """The reads of one run binding and one revalidation."""

    def __init__(self):
        account = {"id": ACTOR_ID, "login": ACTOR, "type": "User"}
        self.run = {
            "id": int(RUN_ID),
            "event": "workflow_dispatch",
            "path": ".github/workflows/targeted-signed-reencode.yml",
            "head_branch": "main",
            "status": "in_progress",
            "head_sha": WORKFLOW_COMMIT,
            "actor": dict(account),
            "triggering_actor": dict(account),
        }
        self.pr = {
            "number": 42,
            "state": "open",
            "merged": False,
            "head": {
                "sha": HEAD,
                "ref": "codex/candidate",
                "repo": {"full_name": REPOSITORY},
            },
            "base": {"sha": BASE, "ref": "main", "repo": {"full_name": REPOSITORY}},
            "user": {"id": 7},
        }
        self.main = BASE
        self.reviews: list[dict] = []
        self.reviews_after: list[dict] | None = None
        self.review_reads = 0
        # The status list of the head; ``statuses_after`` from the second
        # read on (a status added after the provisioner read the list).
        self.statuses: object = [trusted_status()]
        self.statuses_after: object = None
        self.status_reads = 0
        # The statuses of every other commit (the base, an earlier head).
        self.other_commit_statuses: list[dict] = []
        self.paths: list[str] = []

    def __call__(self, path: str):
        self.paths.append(path)
        if path == f"/repos/TheAxiomFoundation/axiom-encode/actions/runs/{RUN_ID}":
            return copy.deepcopy(self.run)
        if path == f"/repos/{REPOSITORY}/pulls/42":
            return copy.deepcopy(self.pr)
        if path == f"/repos/{REPOSITORY}/git/ref/heads/main":
            return {"object": {"sha": self.main}}
        if path.startswith(f"/repos/{REPOSITORY}/pulls/42/reviews"):
            self.review_reads += 1
            if self.reviews_after is not None and self.review_reads > 1:
                return copy.deepcopy(self.reviews_after)
            return copy.deepcopy(self.reviews)
        if path.startswith(f"/repos/{REPOSITORY}/commits/"):
            if path != STATUS_PATH:
                # The statuses of another commit than the exact head.
                return copy.deepcopy(self.other_commit_statuses)
            self.status_reads += 1
            if self.statuses_after is not None and self.status_reads > 1:
                result = self.statuses_after
            else:
                result = self.statuses
            if isinstance(result, Exception):
                raise result
            return copy.deepcopy(result)
        raise AssertionError(f"unexpected read {path}")


def candidate(result):
    """A stand-in for C's live candidate admission (tested in its own module)."""

    def verify(replacement_selector, *, fetch):
        assert replacement_selector == selector().replacement_selector()
        if isinstance(result, Exception):
            raise result
        return copy.deepcopy(result)

    return patch.object(admission, "verify_replacement_candidate", side_effect=verify)


def admitted(github=None, **record_changes) -> dict:
    github = github or FakeGitHub()
    with candidate(record(**record_changes)):
        return run_binding.verify_replacement_run(selector(), fetch=github)


# --- Switched off -------------------------------------------------------------


def test_the_shipped_lane_is_off():
    """The receipt readers are on; the admission switch keeps the lane off."""
    assert admission.REVIEWED_REPLACEMENT_ENABLED is False
    assert receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED is True
    assert run_binding.enabled() is False


@pytest.mark.parametrize(
    "call",
    [
        lambda made: run_binding.verify_replacement_run(made, fetch=FakeGitHub()),
        lambda made: run_binding.selector_file_payload(made, REQUEST),
        lambda made: run_binding.read_selector_file({}),
        lambda made: run_binding.attestation_member({}, REQUEST),
        lambda made: run_binding.revalidate_replacement_run({}, fetch=FakeGitHub()),
        lambda made: selector(),
    ],
    ids=["verify", "selector-file", "read-file", "member", "revalidate", "selector"],
)
@pytest.mark.parametrize("which", ["receipt", "admission", "both"])
def test_every_entry_point_refuses_while_a_switch_is_off(monkeypatch, call, which):
    # The selector is made while the lane is on, so each function's own
    # refusal is what the call meets, not the selector's.
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    made = selector()
    monkeypatch.setattr(
        receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", which == "admission"
    )
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", which == "receipt")
    with pytest.raises(pr_admission.AdmissionError, match="switched off"):
        call(made)


def test_a_truthy_switch_that_is_not_exactly_true_is_off(monkeypatch):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", 1)
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", 1)
    assert run_binding.enabled() is False


# --- The dispatch request -----------------------------------------------------


def test_a_well_formed_request_has_no_issue():
    assert run_binding.replacement_request_problems(REQUEST) == []
    assert (
        run_binding.replacement_request_problems(
            {**REQUEST, "behavior_change_record": {"changes": []}}
        )
        == []
    )


def test_the_parser_names_the_review_binding_schema_of_the_review_module():
    from axiom_encode import reviewed_replacement_review

    assert (
        run_binding.REVIEW_BINDING_SCHEMA == reviewed_replacement_review.BINDING_SCHEMA
    )


@pytest.mark.parametrize(
    "request_value",
    [
        None,
        {},
        {"generator": GENERATOR},
        {**REQUEST, "extra": 1},
        {**REQUEST, "generator": None},
        {**REQUEST, "generator": {"identity": "codex"}},
        {**REQUEST, "generator": {**GENERATOR, "evidence_sha256": "3" * 63}},
        {**REQUEST, "generator": {**GENERATOR, "evidence_sha256": "0" * 64}},
        {
            **REQUEST,
            "generator": {
                **GENERATOR,
                "evidence_sha256": hashlib.sha256(b"").hexdigest(),
            },
        },
        {**REQUEST, "generator": {**GENERATOR, "identity": "bad\nname"}},
        {**REQUEST, "generator": {**GENERATOR, "identity": "axiom-encode"}},
        {
            **REQUEST,
            "generator": {
                **GENERATOR,
                "identity": "axiom-encode promote-reviewed-candidate",
            },
        },
        {**REQUEST, "behavior_change_record": []},
        {**REQUEST, "behavior_change_record": {}},
        {**REQUEST, "behavior_change_record": "declared"},
        {key: value for key, value in REQUEST.items() if key != "review_binding"},
        {**REQUEST, "review_binding": None},
        {**REQUEST, "review_binding": {}},
        {**REQUEST, "review_binding": {"schema": "axiom-encode/other/v1"}},
    ],
)
def test_a_malformed_request_is_refused(request_value):
    assert run_binding.replacement_request_problems(request_value)


@pytest.mark.parametrize("digest", ["0" * 64, hashlib.sha256(b"").hexdigest()])
def test_a_placeholder_evidence_digest_is_refused_by_name(digest):
    # The generator evidence is a dispatcher claim no step can verify; a
    # digest that stands for no evidence is never accepted as one.
    generator = {**GENERATOR, "evidence_sha256": digest}
    assert run_binding.generator_problems(generator) == [
        "replacement generator evidence_sha256 is a placeholder digest"
    ]
    assert run_binding.replacement_request_problems(
        {**REQUEST, "generator": generator}
    ) == ["replacement generator evidence_sha256 is a placeholder digest"]
    assert run_binding.generator_problems(GENERATOR) == []


def test_the_readers_refuse_the_placeholder_digests_of_the_parser():
    assert (
        receipt._PLACEHOLDER_EVIDENCE_SHA256
        == runtime_attestation._PLACEHOLDER_EVIDENCE_SHA256
        == run_binding.PLACEHOLDER_EVIDENCE_SHA256
    )


# --- The dispatch wrapper key -------------------------------------------------


def wrapper(**extra) -> str:
    payload = {
        "schema": "axiom-encode/reviewed-pr-promotion/v1",
        "rulespec_pr": 42,
        "transaction": {
            "schema": "axiom-encode/atomic-source-transaction/v5",
            "source_bundle": [],
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [],
            "require_complete_source_unit": True,
            "manifest_only_refresh": False,
            "reviewed_candidate_promotion": True,
        },
        **extra,
    }
    return json.dumps(payload)


def test_switched_off_the_key_is_refused_as_an_unknown_key():
    unknown = wrapper(require_review_record=True, unknown_key=True)
    with pytest.raises(ValueError) as unknown_error:
        helper.split_atomic_source_input(unknown)
    with pytest.raises(ValueError) as replacement_error:
        helper.split_atomic_source_input(
            wrapper(require_review_record=True, replacement=REQUEST)
        )
    assert str(replacement_error.value) == str(unknown_error.value)


def test_switched_on_the_key_carries_the_request(lane_on):
    parsed = helper.split_atomic_source_input(
        wrapper(require_review_record=True, replacement=REQUEST)
    )
    assert parsed["promotion_replacement"] == REQUEST
    assert parsed["promotion_review_record_required"] is True
    assert parsed["rulespec_pr"] == 42
    # Without the key nothing changes, also with the lane on.
    plain = helper.split_atomic_source_input(wrapper())
    assert "promotion_replacement" not in plain


def test_a_replacement_without_a_review_record_is_refused(lane_on):
    with pytest.raises(ValueError, match="requires require_review_record"):
        helper.split_atomic_source_input(wrapper(replacement=REQUEST))


def test_a_replacement_with_units_is_refused(lane_on, monkeypatch):
    monkeypatch.setattr(pr_admission, "MULTI_UNIT_PROMOTION_ENABLED", True)
    with pytest.raises(ValueError, match="one unit"):
        helper.split_atomic_source_input(
            wrapper(require_review_record=True, replacement=REQUEST, units=[CITATION])
        )


def test_a_malformed_replacement_request_is_refused_by_the_parser(lane_on):
    with pytest.raises(ValueError, match="central validator"):
        helper.split_atomic_source_input(
            wrapper(
                require_review_record=True,
                replacement={
                    **REQUEST,
                    "generator": {**GENERATOR, "identity": "axiom-encode"},
                },
            )
        )


# --- The run binding ----------------------------------------------------------


def test_the_run_binding_admits_one_candidate_of_one_run(lane_on):
    github = FakeGitHub()
    result = admitted(github)
    assert result == {
        "schema": run_binding.ADMISSION_SCHEMA,
        "workflow_commit": WORKFLOW_COMMIT,
        "selector": selector().payload(),
        "admission_basis": pr_admission.BASIS_OWNER_DISPATCH,
        "dispatcher": {
            "login": ACTOR,
            "actor_id": ACTOR_ID,
            "triggering_actor_id": ACTOR_ID,
        },
        "record": record(),
        "review_status": admitted_status(),
    }
    assert github.review_reads == 2
    assert github.status_reads == 1
    assert STATUS_PATH in github.paths
    assert run_binding.admission_problems(result) == []


def test_an_outstanding_change_request_refuses(lane_on):
    github = FakeGitHub()
    github.reviews = [
        {"id": 1, "user": {"id": 9, "login": "someone"}, "state": "CHANGES_REQUESTED"}
    ]
    with pytest.raises(pr_admission.AdmissionError, match="changes requested"):
        admitted(github)


def test_reviews_that_change_during_the_reads_refuse(lane_on):
    github = FakeGitHub()
    github.reviews_after = [
        {"id": 1, "user": {"id": 9, "login": "someone"}, "state": "COMMENTED"}
    ]
    with pytest.raises(pr_admission.AdmissionError, match="reviews changed"):
        admitted(github)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"status": "completed"}, "status expected"),
        ({"head_branch": "feature"}, "head_branch expected"),
        ({"event": "push"}, "event expected"),
        ({"id": 999}, "id expected"),
    ],
)
def test_a_run_that_is_not_the_live_signing_run_refuses(lane_on, change, message):
    github = FakeGitHub()
    github.run.update(change)
    with pytest.raises(pr_admission.AdmissionError, match=message):
        admitted(github)


def test_a_dispatcher_who_is_not_an_enrolled_owner_refuses(lane_on):
    github = FakeGitHub()
    stranger = {"id": 5, "login": ACTOR, "type": "User"}
    github.run["actor"] = dict(stranger)
    with pytest.raises(pr_admission.AdmissionError, match="enrolled signing owner"):
        admitted(github)


def test_another_dispatch_actor_than_the_selector_refuses(lane_on):
    with candidate(record()):
        with pytest.raises(pr_admission.AdmissionError, match="triggering_actor"):
            run_binding.verify_replacement_run(
                selector(actor="MaxGhenis"), fetch=FakeGitHub()
            )


def test_owner_approval_basis_needs_an_exact_head_approval(lane_on, monkeypatch):
    monkeypatch.setattr(pr_admission, "OWNER_APPROVAL_REQUIRED", True)
    with pytest.raises(pr_admission.AdmissionError, match="exact-head"):
        admitted()
    github = FakeGitHub()
    github.reviews = [
        {
            "id": 3,
            "user": {"id": 6076111, "login": "MaxGhenis", "type": "User"},
            "state": "APPROVED",
            "commit_id": HEAD,
        }
    ]
    assert admitted(github)["approvals"] == [{"reviewer_id": 6076111, "review_id": 3}]


def test_a_candidate_admission_refusal_refuses_the_run_binding(lane_on):
    """C's admission refuses a candidate whose bytes moved (another old digest)."""
    refusal = pr_admission.AdmissionError("candidate PR moved during admission")
    with candidate(refusal):
        with pytest.raises(pr_admission.AdmissionError, match="moved"):
            run_binding.verify_replacement_run(selector(), fetch=FakeGitHub())


def test_a_candidate_record_of_another_base_refuses(lane_on):
    with pytest.raises(pr_admission.AdmissionError, match="another base"):
        admitted(base_commit="f" * 40)


# --- The trusted review status ------------------------------------------------


def test_the_shipped_gate_enrols_nobody():
    assert gate.TRUSTED_REVIEW_PUBLISHERS == {}


def test_with_nobody_enrolled_a_perfect_status_refuses(lane_on, monkeypatch):
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {})
    with pytest.raises(pr_admission.AdmissionError, match="no review status"):
        admitted()


def _full_page(entry: dict) -> list[dict]:
    return [copy.deepcopy(entry) for _ in range(review_status.STATUSES_PER_PAGE)]


@pytest.mark.parametrize(
    "statuses, message",
    [
        ([], "no review status by an enrolled publisher"),
        # Another account: no weight, whatever it says.
        (
            [trusted_status(creator={"id": 5, "login": "someone", "type": "User"})],
            "no review status by an enrolled publisher",
        ),
        # The enrolled login on another account id, and the enrolled id
        # under another login or as a bot: not the enrolled identity.
        (
            [trusted_status(creator={"id": 5, "login": PUBLISHER, "type": "User"})],
            "no review status by an enrolled publisher",
        ),
        (
            [
                trusted_status(
                    creator={"id": PUBLISHER_ID, "login": "renamed", "type": "User"}
                )
            ],
            "no review status by an enrolled publisher",
        ),
        (
            [
                trusted_status(
                    creator={"id": PUBLISHER_ID, "login": PUBLISHER, "type": "Bot"}
                )
            ],
            "no review status by an enrolled publisher",
        ),
        # A deleted creator has no identity.
        ([trusted_status(creator=None)], "no review status by an enrolled publisher"),
        # The enrolled publisher, another context.
        (
            [trusted_status(context="axiom/other")],
            "no review status by an enrolled publisher",
        ),
        ([trusted_status(), trusted_status()], "more than one review status"),
        (
            [trusted_status(), trusted_status(state="failure")],
            "more than one review status",
        ),
        ([trusted_status(state="failure")], "not success"),
        ([trusted_status(state="pending")], "not success"),
        ([trusted_status(state="error")], "not success"),
        # A new-module status, a description of another form, none.
        (
            [trusted_status(description="records-sha256:" + "8" * 64)],
            "does not name a replacement review digest",
        ),
        (
            [trusted_status(description=STATUS_DESCRIPTION + "0")],
            "does not name a replacement review digest",
        ),
        (
            [trusted_status(description=None)],
            "does not name a replacement review digest",
        ),
        # Unreadable or incomplete lists.
        (OSError("GitHub unreachable"), "not completely read"),
        ({"message": "Not Found"}, "not completely read"),
        ([trusted_status(), {"context": 1}], "not completely read"),
        (
            [trusted_status(creator={"id": "424242", "login": PUBLISHER})],
            "not completely read",
        ),
    ],
)
def test_the_run_binding_refuses_without_exactly_one_trusted_success(
    lane_on, statuses, message
):
    github = FakeGitHub()
    github.statuses = statuses
    with pytest.raises(pr_admission.AdmissionError, match=message):
        admitted(github)


def test_a_status_on_another_head_does_not_count(lane_on):
    github = FakeGitHub()
    github.statuses = []
    github.other_commit_statuses = [trusted_status()]
    with pytest.raises(pr_admission.AdmissionError, match="no review status"):
        admitted(github)
    assert github.paths.count(STATUS_PATH) == 1


def test_a_list_longer_than_the_pages_read_refuses(lane_on, monkeypatch):
    pages: list[str] = []

    class Paged(FakeGitHub):
        def __call__(self, path):
            if path.startswith(f"/repos/{REPOSITORY}/commits/{HEAD}/statuses"):
                pages.append(path)
                return _full_page(
                    trusted_status(creator={"id": 5, "login": "x", "type": "User"})
                )
            return super().__call__(path)

    with pytest.raises(pr_admission.AdmissionError, match="not completely read"):
        admitted(Paged())
    assert len(pages) == review_status.MAX_STATUS_PAGES


def test_statuses_of_other_accounts_beside_the_trusted_one_carry_no_weight(lane_on):
    github = FakeGitHub()
    stranger = {"id": 5, "login": "someone", "type": "User"}
    github.statuses = [
        trusted_status(state="failure", creator=stranger),
        trusted_status(description="records-sha256:" + "0" * 64, creator=stranger),
        trusted_status(),
    ]
    assert admitted(github)["review_status"] == admitted_status()


@pytest.mark.parametrize(
    "later, message",
    [
        # A second trusted status added after the provisioner read the list.
        (
            [
                trusted_status(),
                trusted_status(description=STATUS_DESCRIPTION[:-1] + "9"),
            ],
            "more than one review status",
        ),
        ([trusted_status(), trusted_status(state="failure")], "more than one"),
        # A list that now names another digest (GitHub edits no status; a
        # reader that sees one is refused all the same).
        (
            [trusted_status(description=STATUS_DESCRIPTION[:-1] + "9")],
            "differs from the provisioned admission",
        ),
        ([], "no review status"),
        (OSError("GitHub unreachable"), "not completely read"),
    ],
)
def test_a_status_that_changed_after_provisioning_refuses_the_recheck(
    lane_on, later, message
):
    """The writer rechecks the run (``revalidate_replacement_run``) right
    before it signs, and the publication recheck after it: both read the
    status list again."""
    github = FakeGitHub()
    result = admitted(github)
    github.statuses_after = later
    with pytest.raises(pr_admission.AdmissionError, match=message):
        run_binding.revalidate_replacement_run(result, fetch=github)
    assert github.status_reads == 2


def test_the_recheck_reads_the_status_of_the_admitted_head(lane_on):
    github = FakeGitHub()
    result = admitted(github)
    assert run_binding.revalidate_replacement_run(result, fetch=github) == result
    assert github.paths.count(STATUS_PATH) == 2


@pytest.mark.parametrize(
    "status",
    [
        None,
        {},
        {**admitted_status(), "state": "success"},
        {**admitted_status(), "creator_id": str(PUBLISHER_ID)},
        {**admitted_status(), "description": "records-sha256:" + "8" * 64},
        {**admitted_status(), "description": STATUS_DESCRIPTION.upper()},
    ],
)
def test_a_run_admission_without_a_well_formed_status_is_refused(lane_on, status):
    result = admitted()
    if status is None:
        del result["review_status"]
    else:
        result["review_status"] = status
    assert run_binding.admission_problems(result)
    with pytest.raises(pr_admission.AdmissionError):
        run_binding.revalidate_replacement_run(result, fetch=FakeGitHub())


def test_the_status_reads_are_in_the_read_budget():
    assert run_binding.STATUS_READS == 1
    assert run_binding.reads_after_preflight() == (
        (4 + run_binding.CANDIDATE_READS + 1)
        + 2 * run_binding.CANDIDATE_REREADS
        + (4 + 1)
        + (4 + 1)
        + 1
    )
    assert run_binding.reads_after_preflight() == 39


# --- The attestation members --------------------------------------------------


def test_the_member_holds_exactly_what_the_writer_reads(lane_on):
    member = run_binding.attestation_member(admitted(), REQUEST)
    assert set(member) == run_binding.ATTESTATION_MEMBERS
    assert member["selector"]["run_id"] == RUN_ID
    assert member["generator"] == GENERATOR
    assert member["behavior_change_record"] is None


@pytest.mark.parametrize(
    "field, value",
    [
        ("candidate_commit", "d" * 40),
        ("rulespec_path", "us/statutes/7/2014/a.yaml"),
        ("citation", "us/statute/7/2014/a"),
        ("pr", 43),
    ],
)
def test_a_record_of_another_candidate_refuses(lane_on, field, value):
    result = admitted()
    result["record"][field] = value
    with pytest.raises(pr_admission.AdmissionError, match="differs from its selector"):
        run_binding.attestation_member(result, REQUEST)


def test_a_malformed_request_refuses_the_member(lane_on):
    with pytest.raises(pr_admission.AdmissionError, match="generator"):
        run_binding.attestation_member(admitted(), {**REQUEST, "generator": {}})


def published(tmp_path, member, run_admission, *, workflow_commit=WORKFLOW_COMMIT):
    runtime = tmp_path / "python"
    runtime.mkdir()
    return provisioner._publish_runtime_attestation(
        runtime,
        "github.com/TheAxiomFoundation/axiom-encode",
        "a" * 40,
        "9.9.9",
        "b" * 64,
        workflow_commit=workflow_commit,
        reviewed_replacement=(member, run_admission),
    )


def test_the_published_attestation_is_what_the_writer_admits(
    lane_on, tmp_path, monkeypatch
):
    """Provisioner output -> protected reader -> the writer's own reader."""
    result = admitted()
    member = run_binding.attestation_member(result, REQUEST)
    path = published(tmp_path, member, result)
    assert runtime_attestation.load_reviewed_replacement_admission(path) == member
    monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, "1")
    with patch.object(
        cli,
        "_load_trusted_runtime_attestation_document",
        side_effect=lambda: (
            runtime_attestation.load_trusted_runtime_attestation_document(path)
        ),
    ):
        assert cli._trusted_reviewed_replacement_admission() == member


def test_an_attestation_of_another_workflow_commit_is_refused_by_both_readers(
    lane_on, tmp_path, monkeypatch
):
    result = admitted()
    member = run_binding.attestation_member(result, REQUEST)
    path = published(tmp_path, member, result, workflow_commit="9" * 40)
    with pytest.raises(RuntimeError, match="another workflow commit"):
        runtime_attestation.load_reviewed_replacement_admission(path)
    monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, "1")
    with patch.object(
        cli,
        "_load_trusted_runtime_attestation_document",
        side_effect=lambda: (
            runtime_attestation.load_trusted_runtime_attestation_document(path)
        ),
    ):
        with pytest.raises(ValueError, match="another workflow commit"):
            cli._trusted_reviewed_replacement_admission()


def _attestation(member, run_admission) -> dict:
    payload = {
        "schema": runtime_attestation.RUNTIME_ATTESTATION_SCHEMA,
        "axiom_encode": {"commit": "a" * 40},
        "workflow_commit": WORKFLOW_COMMIT,
    }
    if member is not None:
        payload["reviewed_replacement_admission"] = member
    if run_admission is not None:
        payload["reviewed_replacement_run"] = run_admission
    return payload


def test_an_attestation_without_a_replacement_has_no_issue():
    assert (
        runtime_attestation.reviewed_replacement_admission_problems(
            _attestation(None, None)
        )
        == []
    )


@pytest.mark.parametrize(
    "defect, message",
    [
        ("member-only", "one reviewed replacement member without the other"),
        ("run-only", "one reviewed replacement member without the other"),
        ("extra-member", "members are not exact"),
        ("selector-fields", "selector fields are not exact"),
        ("authorizing-record", "not an admission record"),
        ("generator", "generator is malformed"),
        ("generator-digest", "generator is malformed"),
        ("generator-placeholder", "generator evidence is a placeholder digest"),
        ("behavior", "behaviour-change record is malformed"),
        ("binding", "review binding is malformed"),
        ("run-differs", "run admission differs"),
    ],
)
def test_a_malformed_replacement_attestation_is_refused(lane_on, defect, message):
    result = admitted()
    member = run_binding.attestation_member(result, REQUEST)
    run_admission = copy.deepcopy(result)
    if defect == "member-only":
        run_admission = None
    elif defect == "run-only":
        member = None
    elif defect == "extra-member":
        member["admission_basis"] = "owner_dispatch"
    elif defect == "selector-fields":
        del member["selector"]["actor"]
    elif defect == "authorizing-record":
        member["record"]["authorizes_signing"] = True
    elif defect == "generator":
        member["generator"] = {"identity": "codex"}
    elif defect == "generator-digest":
        member["generator"] = {**GENERATOR, "evidence_sha256": "A" * 64}
    elif defect == "generator-placeholder":
        member["generator"] = {**GENERATOR, "evidence_sha256": "0" * 64}
    elif defect == "behavior":
        member["behavior_change_record"] = []
    elif defect == "binding":
        member["replacement_review_binding"] = {"schema": "other"}
    elif defect == "run-differs":
        run_admission["record"]["base_commit"] = "f" * 40
    issues = runtime_attestation.reviewed_replacement_admission_problems(
        _attestation(member, run_admission)
    )
    assert any(message in issue for issue in issues), issues


def test_the_loader_refuses_an_attestation_without_a_replacement(tmp_path):
    runtime = tmp_path / "python"
    runtime.mkdir()
    path = provisioner._publish_runtime_attestation(
        runtime,
        "github.com/TheAxiomFoundation/axiom-encode",
        "a" * 40,
        "9.9.9",
        "b" * 64,
    )
    assert "reviewed_replacement_admission" not in json.loads(path.read_text())
    assert "reviewed_replacement_run" not in json.loads(path.read_text())
    with pytest.raises(RuntimeError, match="holds no reviewed replacement"):
        runtime_attestation.load_reviewed_replacement_admission(path)


# --- The publication recheck --------------------------------------------------


def test_the_publication_recheck_passes_when_nothing_moved(lane_on):
    result = admitted()
    assert run_binding.revalidate_replacement_run(result, fetch=FakeGitHub()) == result


@pytest.mark.parametrize(
    "move, message",
    [
        ("main", "differs from provisioned replacement admission"),
        ("run", "protected run changed"),
        ("veto", "changes requested"),
        ("head", "identity, head, or main base differs"),
    ],
)
def test_the_publication_recheck_refuses_a_move(lane_on, move, message):
    result = admitted()
    github = FakeGitHub()
    if move == "main":
        github.main = "9" * 40
        github.pr["base"]["sha"] = "9" * 40
    elif move == "run":
        github.run["status"] = "completed"
    elif move == "veto":
        github.reviews = [
            {"id": 1, "user": {"id": 9, "login": "x"}, "state": "CHANGES_REQUESTED"}
        ]
    elif move == "head":
        github.pr["head"]["sha"] = "d" * 40
    with pytest.raises(pr_admission.AdmissionError, match=message):
        run_binding.revalidate_replacement_run(result, fetch=github)


def test_the_publication_recheck_refuses_a_malformed_admission(lane_on):
    result = admitted()
    del result["dispatcher"]
    with pytest.raises(pr_admission.AdmissionError, match="is not"):
        run_binding.revalidate_replacement_run(result, fetch=FakeGitHub())


# --- The selector file --------------------------------------------------------


def test_the_selector_file_round_trips(lane_on):
    payload = run_binding.selector_file_payload(selector(), REQUEST)
    assert run_binding.read_selector_file(json.loads(json.dumps(payload))) == (
        selector(),
        REQUEST,
    )


@pytest.mark.parametrize(
    "defect",
    ["schema", "extra", "request", "selector-field", "run-id"],
)
def test_a_malformed_selector_file_is_refused(lane_on, defect):
    payload = run_binding.selector_file_payload(selector(), REQUEST)
    if defect == "schema":
        payload["schema"] = "axiom-encode/reviewed-replacement-selector/v0"
    elif defect == "extra":
        payload["approval"] = True
    elif defect == "request":
        payload["request"] = {"generator": GENERATOR}
    elif defect == "selector-field":
        payload["selector"]["approved"] = True
    elif defect == "run-id":
        payload["selector"]["run_id"] = "0"
    with pytest.raises(pr_admission.AdmissionError):
        run_binding.read_selector_file(payload)


# --- The provisioner ----------------------------------------------------------


def _provision(tmp_path, **kwargs):
    return provisioner.provision(
        tmp_path / "destination",
        tmp_path / "supervisor",
        tmp_path / "site",
        "apply",
        "eval",
        "corpus",
        Path("/usr/bin/git"),
        **kwargs,
    )


def test_the_provisioner_refuses_a_replacement_beside_a_new_module_admission(
    tmp_path,
):
    with pytest.raises(SystemExit, match="cannot share one runtime"):
        _provision(
            tmp_path,
            reviewed_pr_selector=tmp_path / "a",
            reviewed_replacement_selector=tmp_path / "b",
            program_rules_engine_binary=tmp_path / "engine",
            program_rules_engine_commit="d" * 40,
        )


def test_the_provisioner_refuses_a_replacement_without_the_program_engine(tmp_path):
    with pytest.raises(SystemExit, match="requires the program engine"):
        _provision(tmp_path, reviewed_replacement_selector=tmp_path / "b")


def test_the_provisioner_refuses_a_replacement_without_an_attested_encoder(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(provisioner, "_signing_trust_roots_payload", lambda *a: {})
    monkeypatch.setattr(
        provisioner, "_verify_program_rules_engine", lambda *a: ("x", "y")
    )
    with pytest.raises(SystemExit, match="requires an attested encoder snapshot"):
        _provision(
            tmp_path,
            reviewed_replacement_selector=tmp_path / "b",
            program_rules_engine_binary=tmp_path / "engine",
            program_rules_engine_commit="d" * 40,
        )


def _exported(tmp_path, body: str) -> Path:
    """An exported encoder tree whose run binding imports a sibling relatively."""
    package = tmp_path / "exported" / "axiom_encode"
    package.mkdir(parents=True)
    # Never executed: the provisioner does not run the package __init__.
    (package / "__init__.py").write_text("raise SystemExit('package init ran')\n")
    (package / "sibling.py").write_text("MARK = 'exported'\n")
    (package / "reviewed_replacement_run.py").write_text(
        "from .sibling import MARK\n" + body
    )
    return package


_STUB = """
def read_selector_file(value):
    assert value["selector"]["run_id"] == "12345"
    return value["selector"], value["request"]
def verify_replacement_run(selector):
    return {"workflow_commit": "%s", "selector": selector, "mark": MARK}
def attestation_member(admission, request):
    return {"workflow_commit": admission["workflow_commit"], "request": request}
"""


@pytest.mark.parametrize(
    "commit, refused", [(WORKFLOW_COMMIT, False), ("f" * 40, True)]
)
def test_the_provisioner_uses_the_exported_run_binding(tmp_path, commit, refused):
    package = _exported(tmp_path, _STUB % WORKFLOW_COMMIT)
    selector_file = tmp_path / "selector.json"
    selector_file.write_text(
        json.dumps({"selector": {"run_id": RUN_ID}, "request": REQUEST})
    )
    if refused:
        with pytest.raises(SystemExit, match="attested workflow commit"):
            provisioner._verify_reviewed_replacement_selector(
                package, selector_file, commit
            )
        return
    member, run_admission = provisioner._verify_reviewed_replacement_selector(
        package, selector_file, commit
    )
    assert run_admission["mark"] == "exported"
    assert member == {"workflow_commit": WORKFLOW_COMMIT, "request": REQUEST}


def test_the_provisioner_turns_a_refusal_into_a_refused_provision(tmp_path):
    package = _exported(
        tmp_path,
        "def read_selector_file(value):\n"
        "    raise ValueError('the run binding refused')\n",
    )
    selector_file = tmp_path / "selector.json"
    selector_file.write_text("{}")
    with pytest.raises(SystemExit, match="the run binding refused"):
        provisioner._verify_reviewed_replacement_selector(
            package, selector_file, WORKFLOW_COMMIT
        )


def test_the_provisioner_refuses_an_oversized_selector(tmp_path):
    package = _exported(tmp_path, _STUB % WORKFLOW_COMMIT)
    selector_file = tmp_path / "selector.json"
    selector_file.write_bytes(b" " * (provisioner._MAX_REPLACEMENT_SELECTOR_BYTES + 1))
    with pytest.raises(SystemExit, match="oversized"):
        provisioner._verify_reviewed_replacement_selector(
            package, selector_file, WORKFLOW_COMMIT
        )


def test_the_provisioner_refuses_an_encoder_without_the_run_binding(tmp_path):
    package = tmp_path / "exported" / "axiom_encode"
    package.mkdir(parents=True)
    with pytest.raises(SystemExit, match="absent from attested encoder"):
        provisioner._verify_reviewed_replacement_selector(
            package, tmp_path / "selector.json", WORKFLOW_COMMIT
        )


def test_the_real_exported_encoder_refuses_while_the_lane_is_off(tmp_path):
    """The source tree as the provisioner loads it: switched off, no read."""
    selector_file = tmp_path / "selector.json"
    selector_file.write_text(json.dumps({}))
    with pytest.raises(SystemExit, match="switched off"):
        provisioner._verify_reviewed_replacement_selector(
            ROOT / "src" / "axiom_encode", selector_file, WORKFLOW_COMMIT
        )


def test_the_exported_binding_resolves_absolute_imports_to_the_exported_tree(
    tmp_path,
):
    """``from axiom_encode.x import`` finds the exported file, not the
    installed package, and the exported ``__init__`` is never run."""
    package = _exported(
        tmp_path,
        "from axiom_encode.sibling import MARK as ABSOLUTE\n"
        + (_STUB % WORKFLOW_COMMIT).replace('"mark": MARK', '"mark": ABSOLUTE'),
    )
    (package / "sibling.py").write_text("MARK = 'exported absolute'\n")
    selector_file = tmp_path / "selector.json"
    selector_file.write_text(
        json.dumps({"selector": {"run_id": RUN_ID}, "request": REQUEST})
    )
    _member, run_admission = provisioner._verify_reviewed_replacement_selector(
        package, selector_file, WORKFLOW_COMMIT
    )
    assert run_admission["mark"] == "exported absolute"


def test_a_module_loaded_from_outside_the_exported_tree_refuses(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("VALUE = 1\n")
    package = _exported(
        tmp_path,
        "import importlib.util, sys\n"
        f"_spec = importlib.util.spec_from_file_location('axiom_encode.outside', {str(outside)!r})\n"
        "_module = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(_module)\n"
        "sys.modules['axiom_encode.outside'] = _module\n" + _STUB % WORKFLOW_COMMIT,
    )
    selector_file = tmp_path / "selector.json"
    selector_file.write_text(
        json.dumps({"selector": {"run_id": RUN_ID}, "request": REQUEST})
    )
    with pytest.raises(SystemExit, match="outside the attested encoder"):
        provisioner._verify_reviewed_replacement_selector(
            package, selector_file, WORKFLOW_COMMIT
        )


def test_an_unexpected_error_in_the_binding_is_a_refusal(tmp_path):
    package = _exported(
        tmp_path,
        "def read_selector_file(value):\n    return value['missing'], None\n",
    )
    selector_file = tmp_path / "selector.json"
    selector_file.write_text("{}")
    with pytest.raises(SystemExit, match="admission refused: 'missing'"):
        provisioner._verify_reviewed_replacement_selector(
            package, selector_file, WORKFLOW_COMMIT
        )


def test_the_argument_parser_reads_the_replacement_selector(tmp_path):
    args = provisioner._argument_parser().parse_args(
        [
            "--destination",
            "d",
            "--supervisor",
            "s",
            "--site-packages",
            "p",
            "--apply-root",
            "a",
            "--eval-root",
            "e",
            "--corpus-release-root",
            "c",
            "--git",
            "/usr/bin/git",
            "--reviewed-replacement-selector",
            str(tmp_path / "selector.json"),
        ]
    )
    assert args.reviewed_replacement_selector == tmp_path / "selector.json"


# --- The workflow -------------------------------------------------------------


def step(name: str) -> dict:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    return next(
        item for item in workflow["jobs"]["encode"]["steps"] if item.get("name") == name
    )


def test_the_preflight_names_a_separate_replacement_selector():
    run = step("Preflight live reviewed PR promotion")["run"]
    assert (
        '--replacement-selector "$RUNNER_TEMP/reviewed-replacement-selector.json"'
        in run
    )


def provision_fragment() -> str:
    run = step("Provision protected signing supervisor")["run"]
    start = run.index("          reviewed_pr_args=()".strip())
    end = run.index("# Exactly the parse step's output")
    return run[start:end]


@pytest.mark.parametrize(
    "replacement, live, engine, expected",
    [
        (
            "true",
            "true",
            "true",
            "--reviewed-replacement-selector $RUNNER_TEMP/reviewed-replacement-selector.json",
        ),
        (
            "false",
            "true",
            "true",
            "--reviewed-pr-selector $RUNNER_TEMP/reviewed-pr-selector.json",
        ),
        ("false", "false", "true", ""),
        ("", "false", "false", ""),
        ("true", "true", "false", None),
        ("true", "false", "true", None),
    ],
)
def test_the_provisioner_receives_exactly_one_selector(
    tmp_path, replacement, live, engine, expected
):
    script = (
        "set -euo pipefail\n"
        + provision_fragment()
        + 'printf "%s\\n" "${reviewed_pr_args[*]:-}"\n'
    )
    completed = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                "PATH": os.environ.get("PATH", os.defpath),
                "RUNNER_TEMP": "$RUNNER_TEMP",
                "LIVE_REPLACEMENT_ADMISSION": replacement,
                "LIVE_PR_ADMISSION": live,
                "PROGRAM_ENGINE_ENABLED": engine,
            }
        ),
    )
    if expected is None:
        assert completed.returncode != 0
        return
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == expected


def test_the_provision_step_checks_the_members_with_the_protected_reader():
    provision = step("Provision protected signing supervisor")
    assert (
        provision["env"]["LIVE_REPLACEMENT_ADMISSION"]
        == "${{ steps.reviewed_pr_admission.outputs.replacement }}"
    )
    assert "load_reviewed_replacement_admission" in provision["run"]
    assert "test -x /opt/axiom-compose-verification/axiom-compose" in provision["run"]


def provision_check_script() -> str:
    run = step("Provision protected signing supervisor")["run"]
    body = run.split("python -I - <<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    # The test reads its own attestation file instead of the protected one.
    return body.replace(
        "load_reviewed_replacement_admission()",
        'load_reviewed_replacement_admission(os.environ.get("TEST_ATTESTATION"))',
    )


@pytest.mark.parametrize(
    "change",
    [
        None,
        "run",
        "country",
        "pr",
        "head",
        "path",
        "citation",
        "generator",
        "record",
        "binding",
        "bundle-digest",
    ],
)
def test_the_provision_step_refuses_members_of_another_dispatch(
    lane_on, tmp_path, change
):
    result = admitted()
    path = published(tmp_path, run_binding.attestation_member(result, REQUEST), result)
    variables = {
        "GITHUB_RUN_ID": RUN_ID,
        "COUNTRY": "us",
        "RULESPEC_REF": HEAD,
        "REPLACE_RULESPEC_PATH": PRIMARY,
        "CITATION": CITATION,
    }
    request = copy.deepcopy(REQUEST)
    rulespec_pr = 42
    if change == "run":
        variables["GITHUB_RUN_ID"] = "999"
    elif change == "country":
        variables["COUNTRY"] = "ca"
    elif change == "pr":
        rulespec_pr = 43
    elif change == "head":
        variables["RULESPEC_REF"] = "d" * 40
    elif change == "path":
        variables["REPLACE_RULESPEC_PATH"] = "us/statutes/7/2017/b.yaml"
    elif change == "citation":
        variables["CITATION"] = "us/statute/7/2017/b"
    elif change == "generator":
        request["generator"] = {**GENERATOR, "identity": "claude:other"}
    elif change == "record":
        request["behavior_change_record"] = {"changes": ["declared"]}
    elif change == "binding":
        request["review_binding"] = {**BINDING, "digest": "8" * 64}
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(LANE_ON)
    payload = json.loads(wrapper(require_review_record=True, replacement=request))
    payload["rulespec_pr"] = rulespec_pr
    source_input = tmp_path / "source-bundle-input.json"
    source_input.write_text(json.dumps(payload))
    source_digest = hashlib.sha256(source_input.read_bytes()).hexdigest()
    if change == "bundle-digest":
        source_digest = "0" * 64
    completed = subprocess.run(
        [sys.executable, "-"],
        input=provision_check_script(),
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                "PATH": os.environ.get("PATH", os.defpath),
                "PYTHONPATH": os.pathsep.join([str(site), str(ROOT / "src")]),
                "PYTHONDONTWRITEBYTECODE": "1",
                "TEST_ATTESTATION": str(path),
                "ATOMIC_SOURCE_JSON_FILE": str(source_input),
                "ATOMIC_SOURCE_JSON_SHA256": source_digest,
                **variables,
            }
        ),
    )
    if change is None:
        assert completed.returncode == 0, completed.stderr
    else:
        assert completed.returncode != 0
        expected = (
            "differs from its digest"
            if change == "bundle-digest"
            else "differs from this run's dispatch"
        )
        assert expected in completed.stderr, completed.stderr


def promotion_fragment() -> str:
    run = step("Encode, review, validate, and apply")["run"]
    start = run.index('            review_record_required="$(jq -r \\'.strip())
    end = run.index('queue_operation command "${promotion_args[@]}"')
    return run[start:end]


@pytest.mark.parametrize(
    "payload, preflight, compose, expected",
    [
        ({"promotion_review_record_required": True}, "false", True, "record"),
        (
            {
                "promotion_review_record_required": True,
                "promotion_replacement": REQUEST,
            },
            "true",
            True,
            "record --replace",
        ),
        # The parse and the preflight disagree: the step stops.
        ({"promotion_review_record_required": True}, "true", True, None),
        (
            {
                "promotion_review_record_required": True,
                "promotion_replacement": REQUEST,
            },
            "false",
            True,
            None,
        ),
        # No composer for whole-tree validation: the step stops.
        (
            {
                "promotion_review_record_required": True,
                "promotion_replacement": REQUEST,
            },
            "true",
            False,
            None,
        ),
    ],
)
def test_the_writer_is_called_with_replace_only_for_an_admitted_replacement(
    tmp_path, payload, preflight, compose, expected
):
    fragment = promotion_fragment().replace(
        "/opt/axiom-compose-verification/axiom-compose", str(tmp_path / "compose")
    )
    if compose:
        (tmp_path / "compose").write_text("#!/bin/sh\n")
        (tmp_path / "compose").chmod(0o755)
    script = (
        "set -euo pipefail\n"
        "promotion_args=()\n"
        + fragment.replace(
            '"$RUNNER_TEMP/promotion-review-records/candidate-review-records.json"',
            "",
        ).replace("--require-review-record", "record")
        + 'printf "%s\\n" "${promotion_args[*]}"\n'
    )
    completed = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                "PATH": os.environ.get("PATH", os.defpath),
                "atomic_source_payload": json.dumps(payload),
                "REVIEW_RECORD_REQUIRED": "true",
                "REVIEWED_REPLACEMENT": preflight,
            }
        ),
    )
    if expected is None:
        assert completed.returncode != 0
        return
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.split() == expected.split()


# --- The packaging step -------------------------------------------------------


def package_script() -> str:
    marker = (
        '"${workflow_python[@]}" - \\\n'
        '  "$artifact/context-manifest.json" \\\n'
        "  \"$artifact/apply-manifests.json\" <<'PY'\n"
    )
    return (
        step("Package exact generated changes")["run"]
        .split(marker, 1)[1]
        .split('\nPY\n"${workflow_python[@]}" - "$artifact/metadata.json"', 1)[0]
    )


LANE_ON = (
    "from axiom_encode import reviewed_replacement_admission as a\n"
    "from axiom_encode import reviewed_replacement_receipt as r\n"
    "a.REVIEWED_REPLACEMENT_ENABLED = True\n"
    "r.REVIEWED_REPLACEMENT_RECEIPT_ENABLED = True\n"
)


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=repository, text=True
    ).strip()


class Packaging:
    """The workflow's packaging code over a checkout after a replacement."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.rulespec = tmp_path / "rulespec-us"
        self.rulespec.mkdir()
        for arguments in (
            ["init", "-q"],
            ["config", "user.email", "test@example.com"],
            ["config", "user.name", "Test"],
        ):
            _git(self.rulespec, *arguments)
        # The candidate head: the new module and both old owners.
        for path, text in (
            (PRIMARY, "new\n"),
            (COMPANION, "[]\n"),
            (CANONICAL_OWNER, "{}\n"),
            (JURISDICTION_OWNER, "{}\n"),
        ):
            (self.rulespec / path).parent.mkdir(parents=True, exist_ok=True)
            (self.rulespec / path).write_text(text)
        _git(self.rulespec, "add", "-A")
        _git(self.rulespec, "commit", "-qm", "candidate")
        self.ref = _git(self.rulespec, "rev-parse", "HEAD")
        (tmp_path / "source-bundle.json").write_text("[]\n")
        (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n")
        self.artifact = tmp_path / "artifact"
        self.artifact.mkdir()

    def superseded(self, *paths: str) -> list[dict]:
        return [
            {"path": path, "sha256": "6" * 64, "layout": "x", "evidence": "y"}
            for path in paths
        ]

    def sign(self, *, at=CANONICAL_OWNER, receipt_value="default", delete=True):
        """What the writer leaves: the canonical owner rewritten, others deleted."""
        if receipt_value == "default":
            receipt_value = {
                "rulespec_path": PRIMARY,
                "candidate_commit": self.ref,
                "predecessor": {
                    "superseded_manifests": self.superseded(
                        CANONICAL_OWNER, JURISDICTION_OWNER
                    )
                },
            }
        payload = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "tool": "axiom-encode promote-reviewed-candidate",
            "citation": CITATION,
            "reviewed_rulespec_ref": self.ref,
            "applied_files": [
                {"path": PRIMARY, "sha256": "1" * 64},
                {"path": COMPANION, "sha256": "2" * 64},
            ],
        }
        if receipt_value is not None:
            payload["reviewed_replacement"] = receipt_value
        target = self.rulespec / at
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        if delete:
            (self.rulespec / JURISDICTION_OWNER).unlink()

    def run(self, *, replacement=True):
        event = self.tmp_path / "event.json"
        event.write_text(
            json.dumps({"inputs": {"citation": CITATION, "review_finding": ""}})
        )
        site = self.tmp_path / "site"
        site.mkdir(exist_ok=True)
        (site / "sitecustomize.py").write_text(LANE_ON)
        extra = {"require_review_record": True}
        if replacement:
            extra["replacement"] = REQUEST
        return subprocess.run(
            [
                sys.executable,
                "-",
                str(self.artifact / "context-manifest.json"),
                str(self.artifact / "apply-manifests.json"),
            ],
            cwd=self.tmp_path,
            input=package_script(),
            check=False,
            capture_output=True,
            text=True,
            env=Names(
                {
                    "PATH": os.environ.get("PATH", os.defpath),
                    "PYTHONPATH": os.pathsep.join([str(site), str(ROOT / "src")]),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "CITATION": CITATION,
                    "REVIEW_FINDING": "",
                    "RUNNER_TEMP": str(self.tmp_path),
                    "RULESPEC_CHECKOUT": "rulespec-us",
                    "RULESPEC_REF": self.ref,
                    "REPLACE_RULESPEC_PATH": PRIMARY,
                    "ATOMIC_SOURCE_JSON": wrapper(**extra),
                    "GITHUB_EVENT_PATH": str(event),
                    "GITHUB_SHA": "a" * 40,
                    "AXIOM_ENCODER_COMMIT": "b" * 40,
                }
            ),
        )


REPLACEMENT_REFUSAL = (
    "reviewed replacement manifest, receipt or deleted owners differ from the "
    "requested replacement"
)


def test_a_replacement_packages_its_canonical_owner_and_deletions(tmp_path):
    packaging = Packaging(tmp_path)
    packaging.sign()
    completed = packaging.run()
    assert completed.returncode == 0, completed.stderr
    items = json.loads((packaging.artifact / "apply-manifests.json").read_text())[
        "items"
    ]
    owner = packaging.rulespec / CANONICAL_OWNER
    assert items == [
        {
            "citation": CITATION,
            "path": CANONICAL_OWNER,
            "sha256": hashlib.sha256(owner.read_bytes()).hexdigest(),
        }
    ]


@pytest.mark.parametrize(
    "defect",
    [
        "undeleted-owner",
        "extra-deletion",
        "no-receipt",
        "receipt-of-another-path",
        "receipt-of-another-candidate",
        "pin-cascade",
        "owner-not-superseded",
        "malformed-superseded",
    ],
)
def test_a_replacement_with_another_change_set_fails_the_run(tmp_path, defect):
    packaging = Packaging(tmp_path)
    good = {
        "rulespec_path": PRIMARY,
        "candidate_commit": packaging.ref,
        "predecessor": {
            "superseded_manifests": packaging.superseded(
                CANONICAL_OWNER, JURISDICTION_OWNER
            )
        },
    }
    if defect == "undeleted-owner":
        packaging.sign(delete=False)
    elif defect == "extra-deletion":
        packaging.sign()
        (packaging.rulespec / COMPANION).unlink()
    elif defect == "no-receipt":
        packaging.sign(receipt_value=None)
    elif defect == "receipt-of-another-path":
        packaging.sign(
            receipt_value={**good, "rulespec_path": "us/statutes/7/2014/a.yaml"}
        )
    elif defect == "receipt-of-another-candidate":
        packaging.sign(receipt_value={**good, "candidate_commit": "d" * 40})
    elif defect == "pin-cascade":
        packaging.sign(receipt_value={**good, "pin_cascade": {}})
    elif defect == "owner-not-superseded":
        packaging.sign(
            receipt_value={
                **good,
                "predecessor": {
                    "superseded_manifests": packaging.superseded(CANONICAL_OWNER)
                },
            }
        )
    elif defect == "malformed-superseded":
        packaging.sign(
            receipt_value={**good, "predecessor": {"superseded_manifests": "all"}}
        )
    completed = packaging.run()
    assert completed.returncode != 0
    assert REPLACEMENT_REFUSAL in completed.stderr, completed.stderr
    assert not (packaging.artifact / "apply-manifests.json").exists()


def test_a_new_module_promotion_with_a_replacement_receipt_fails_the_run(tmp_path):
    packaging = Packaging(tmp_path)
    packaging.sign(delete=False)
    completed = packaging.run(replacement=False)
    assert completed.returncode != 0
    assert "a new-module promotion carries a replacement receipt" in completed.stderr


# --- The preflight and the publication recheck script ------------------------


SCRIPT = ROOT / "scripts/prepare_reviewed_pr_promotion.py"


@pytest.fixture
def script(monkeypatch, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("replacement_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, value in {
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_REPOSITORY": "TheAxiomFoundation/axiom-encode",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_RUN_ID": RUN_ID,
        "DISPATCH_ACTOR": ACTOR,
    }.items():
        monkeypatch.setenv(name, value)
    if "AXIOM_ADMISSION_READ_TOKEN" in os.environ:
        unset_variable(monkeypatch, "AXIOM_ADMISSION_READ_TOKEN")
    monkeypatch.setattr(
        "sys.argv",
        [
            str(SCRIPT),
            "prepare",
            "--repo",
            str(tmp_path),
            "--selector",
            str(tmp_path / "selector.json"),
            "--replacement-selector",
            str(tmp_path / "replacement-selector.json"),
        ],
    )
    monkeypatch.setattr(
        module.subprocess,
        "check_output",
        hides_environment(lambda *a, **kw: HEAD + "\n"),
    )
    return module


def replacement_dispatch(**extra) -> dict:
    return {
        "country": "us",
        "citation": CITATION,
        "rulespec_ref": HEAD,
        "replace_rulespec_path": PRIMARY,
        "pr_base_branch": "codex/candidate",
        "open_pr": True,
        "source_bundle_json": wrapper(
            require_review_record=True, replacement=REQUEST, **extra
        ),
    }


def test_switched_off_the_preflight_refuses_a_replacement_dispatch(
    script, monkeypatch, tmp_path
):
    monkeypatch.setenv("DISPATCH_JSON", json.dumps(replacement_dispatch()))
    with pytest.raises(ValueError, match="exactly transaction and rulespec_pr"):
        script.main()
    assert not (tmp_path / "replacement-selector.json").exists()
    assert not (tmp_path / "output").exists()


def test_the_preflight_writes_the_replacement_selector(
    lane_on, script, monkeypatch, tmp_path
):
    calls = []

    def verify(selector_value, **switches):
        calls.append((selector_value, switches))
        return {}

    monkeypatch.setattr(run_binding, "verify_replacement_run", verify)
    monkeypatch.setenv("DISPATCH_JSON", json.dumps(replacement_dispatch()))
    script.main()
    payload = json.loads((tmp_path / "replacement-selector.json").read_text())
    assert run_binding.read_selector_file(payload) == (selector(), REQUEST)
    assert calls == [
        (
            selector(),
            {
                "may_wait_for_reset": True,
                "reserve_reads": run_binding.reads_after_preflight(),
                "read_token": "",
            },
        )
    ]
    assert (tmp_path / "output").read_text() == "enabled=true\nreplacement=true\n"
    # The new-module selector is not written.
    assert not (tmp_path / "selector.json").exists()


@pytest.mark.parametrize("defect", ["path", "head", "no-flag", "refused"])
def test_the_preflight_refuses_an_unbound_replacement(
    lane_on, script, monkeypatch, tmp_path, defect
):
    inputs = replacement_dispatch()
    if defect == "path":
        inputs["replace_rulespec_path"] = "us/statutes/7/2017/b.yaml"
    elif defect == "head":
        monkeypatch.setattr(
            script.subprocess,
            "check_output",
            hides_environment(lambda *a, **kw: "d" * 40 + "\n"),
        )
    elif defect == "no-flag":
        monkeypatch.setattr("sys.argv", sys.argv[:-2])

    def verify(selector_value, **switches):
        if defect == "refused":
            raise pr_admission.AdmissionError(
                "candidate reviews changed during admission"
            )
        return {}

    monkeypatch.setattr(run_binding, "verify_replacement_run", verify)
    monkeypatch.setenv("DISPATCH_JSON", json.dumps(inputs))
    message = {
        "path": "canonical source path",
        "head": "exact reviewed head",
        "no-flag": "needs --replacement-selector",
        "refused": "reviews changed",
    }[defect]
    with pytest.raises(ValueError, match=message):
        script.main()
    assert not (tmp_path / "replacement-selector.json").exists()
    assert not (tmp_path / "output").exists()


def test_the_publication_recheck_runs_in_the_protected_runtime(
    script, monkeypatch, tmp_path
):
    attestation = tmp_path / "runtime-attestation.json"
    attestation.write_text(json.dumps({"reviewed_replacement_run": {}}))
    monkeypatch.setenv("AXIOM_ADMISSION_READ_TOKEN", "ghs_" + "T" * 36)
    calls = []

    @hides_environment
    def run(argv, **options):
        calls.append(
            (argv, "AXIOM_ADMISSION_READ_TOKEN" in options["env"], options["check"])
        )
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(script.subprocess, "run", run)
    monkeypatch.setattr(
        "sys.argv", ["prepare", "verify-publication", "--attestation", str(attestation)]
    )
    script.main()
    [(argv, token_passed, check)] = calls
    assert argv[:4] == ["/opt/axiom-verification/python/bin/python", "-I", "-B", "-c"]
    assert argv[5:] == [str(attestation)]
    assert "revalidate_replacement_run" in argv[4]
    # The recheck never reads the step's token.
    assert token_passed is False and check is False


def test_the_publication_recheck_with_the_real_interpreter_refuses_while_off(
    script, monkeypatch, tmp_path
):
    """The child imports the package and reads a real attestation; the lane
    is off, so it refuses before any GitHub read."""
    path = published(tmp_path, {"member": True}, {"run": True})
    monkeypatch.setattr(script, "TRUSTED_PYTHON", sys.executable)
    monkeypatch.setattr(
        "sys.argv", ["prepare", "verify-publication", "--attestation", str(path)]
    )
    with pytest.raises(ValueError, match="recheck refused: .*switched off"):
        script.main()


def test_a_refused_publication_recheck_stops_the_step(script, monkeypatch, tmp_path):
    attestation = tmp_path / "runtime-attestation.json"
    attestation.write_text(json.dumps({"reviewed_replacement_run": {}}))
    monkeypatch.setattr(
        script.subprocess,
        "run",
        hides_environment(
            lambda argv, **options: subprocess.CompletedProcess(
                argv, 1, "", "Traceback\nAdmissionError: protected run changed\n"
            )
        ),
    )
    monkeypatch.setattr(
        "sys.argv", ["prepare", "verify-publication", "--attestation", str(attestation)]
    )
    with pytest.raises(ValueError, match="protected run changed"):
        script.main()


def test_the_publication_recheck_refuses_both_admissions(script, monkeypatch, tmp_path):
    attestation = tmp_path / "runtime-attestation.json"
    attestation.write_text(
        json.dumps({"reviewed_replacement_run": {}, "reviewed_pr_admission": {}})
    )
    monkeypatch.setattr(
        "sys.argv", ["prepare", "verify-publication", "--attestation", str(attestation)]
    )
    with pytest.raises(ValueError, match="new-module and a replacement"):
        script.main()
