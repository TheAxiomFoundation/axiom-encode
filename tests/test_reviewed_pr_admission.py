"""Fail-closed review evidence for reusable protected candidate promotion."""

import base64
import copy
import hashlib
import inspect
import json
from dataclasses import replace

import pytest

from axiom_encode import reviewed_pr_admission as admission_module
from axiom_encode.reviewed_pr_admission import (
    AdmissionError,
    PromotionSelector,
    revalidate_admission,
    verify_reviewed_pr,
)

HEAD = "a" * 40
BASE = "b" * 40
PATH = "us-az/policies/des/faa5/medical/block-7.yaml"
SELECTOR = PromotionSelector(
    "us",
    42,
    HEAD,
    "us-az/manual/des/faa5/medical/block-7",
    PATH,
    "codex/medical",
    "PavelMakarchuk",
    "12345",
)
# A promotable primary: the citation and a 64-hex pin, in the plain block form.
PIN = "d" * 64
PRIMARY = (
    "format: rulespec/v1\n"
    "module:\n"
    "  source_verification:\n"
    f"    corpus_citation_path: {SELECTOR.citation}\n"
    f"    source_sha256: {PIN}\n"
    "  summary: |-\n"
    "    Synthetic fixture text.\n"
    "rules: []\n"
).encode()


def _fixture_bytes(path: str) -> bytes:
    return PRIMARY if path == PATH else ("fixture " + path).encode()


def _set_primary(api: dict, raw: bytes) -> None:
    entry = api[f"{ROOT}/contents/{PATH}?ref={HEAD}"]
    entry["content"] = base64.b64encode(raw).decode()
    entry["size"] = len(raw)


ROOT = "/repos/TheAxiomFoundation/rulespec-us"
PR = ROOT + "/pulls/42"
RUN = "/repos/TheAxiomFoundation/axiom-encode/actions/runs/12345"
REVIEWS = PR + "/reviews?per_page=100&page=1"
PAVEL = {"id": 110687043, "login": "PavelMakarchuk"}
DISPATCHER = {
    "login": "PavelMakarchuk",
    "actor_id": 110687043,
    "triggering_actor_id": 110687043,
}


@pytest.fixture(
    autouse=True, params=[True, False], ids=["approval-required", "owner-dispatch"]
)
def approval_required(request, monkeypatch):
    """Every test runs under both policies unless it pins one."""
    monkeypatch.setattr(admission_module, "OWNER_APPROVAL_REQUIRED", request.param)
    return request.param


# The rule in force before #2301: these tests are unchanged and pin the policy.
approval_policy = pytest.mark.parametrize(
    "approval_required", [True], indirect=True, ids=["approval-required"]
)
dispatch_policy = pytest.mark.parametrize(
    "approval_required", [False], indirect=True, ids=["owner-dispatch"]
)


@pytest.fixture
def api():
    files = [PATH, SELECTOR.companion]
    review = {
        "id": 1,
        "state": "APPROVED",
        "commit_id": HEAD,
        "user": {"id": 6076111, "login": "MaxGhenis", "type": "User"},
    }
    result = {
        "/repos/TheAxiomFoundation/axiom-encode/actions/runs/12345": {
            "id": 12345,
            "event": "workflow_dispatch",
            "path": ".github/workflows/targeted-signed-reencode.yml",
            "head_branch": "main",
            "head_sha": "e" * 40,
            "status": "in_progress",
            "actor": {**PAVEL, "type": "User"},
            "triggering_actor": {**PAVEL, "type": "User"},
        },
        PR: {
            "number": 42,
            "state": "open",
            "merged": False,
            "changed_files": 2,
            "head": {
                "sha": HEAD,
                "ref": SELECTOR.branch,
                "repo": {"full_name": SELECTOR.repository},
            },
            "base": {
                "sha": BASE,
                "ref": "main",
                "repo": {"full_name": SELECTOR.repository},
            },
            "user": {"id": 110687043},
        },
        ROOT + "/git/ref/heads/main": {"object": {"sha": BASE}},
        ROOT + f"/compare/{BASE}...{HEAD}": {
            "status": "ahead",
            "merge_base_commit": {"sha": BASE},
            "files": [{"filename": p, "status": "added"} for p in files],
        },
        ROOT + f"/git/trees/{BASE}?recursive=1": {"truncated": False, "tree": []},
        ROOT + "/git/ref/heads/codex%2Fmedical": {"object": {"sha": HEAD}},
        PR + "/files?per_page=100&page=1": [
            {"filename": p, "status": "added"} for p in files
        ],
        PR + "/reviews?per_page=100&page=1": [review],
        ROOT + f"/git/trees/{HEAD}?recursive=1": {
            "truncated": False,
            "tree": [
                {"path": p, "type": "blob", "mode": "100644", "sha": "c" * 40}
                for p in files
            ],
        },
    }
    for path in files:
        raw = _fixture_bytes(path)
        result[f"{ROOT}/contents/{path}?ref={HEAD}"] = {
            "type": "file",
            "path": path,
            "encoding": "base64",
            "content": base64.b64encode(raw).decode(),
            "size": len(raw),
            "sha": "c" * 40,
        }
    return result


@approval_policy
def test_exact_bound_admission(api):
    result = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert result["record"]["base_sha"] == BASE
    assert (
        result["record"]["binding"]["rulespec_sha256"]
        == hashlib.sha256(PRIMARY).hexdigest()
    )
    assert result["record"]["pr_base_branch"] == SELECTOR.branch
    assert result["approvals"] == [{"review_id": 1, "reviewer_id": 6076111}]
    assert result["admission_basis"] == "owner_approval"
    assert "dispatcher" not in result
    assert "approval" in result["record"]["purpose"]


@pytest.mark.parametrize(
    "field,value",
    [("state", "closed"), ("merged", True), ("number", 43), ("changed_files", 3)],
)
def test_wrong_pr(api, field, value):
    api[PR][field] = value
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize(
    "side,field,value",
    [
        ("head", "sha", BASE),
        ("head", "ref", "other"),
        ("base", "ref", "stacked"),
        ("base", "sha", HEAD),
    ],
)
def test_wrong_head_or_base(api, side, field, value):
    api[PR][side][field] = value
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_fork(api):
    api[PR]["head"]["repo"]["full_name"] = "attacker/rulespec-us"
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@approval_policy
@pytest.mark.parametrize(
    "state", ["DISMISSED", "CHANGES_REQUESTED", "COMMENTED", "PENDING"]
)
def test_nonapproval(api, state):
    api[PR + "/reviews?per_page=100&page=1"][0]["state"] = state
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@approval_policy
@pytest.mark.parametrize(
    "change", ["stale", "author", "actor", "bot", "recycled_login", "unknown_reviewer"]
)
def test_independent_owner_approval(api, change):
    review = api[PR + "/reviews?per_page=100&page=1"][0]
    selector = SELECTOR
    if change == "stale":
        review["commit_id"] = BASE
    if change == "author":
        api[PR]["user"]["id"] = 6076111
    if change == "actor":
        selector = replace(SELECTOR, actor="MaxGhenis")
        api["/repos/TheAxiomFoundation/axiom-encode/actions/runs/12345"][
            "triggering_actor"
        ]["login"] = "MaxGhenis"
    if change == "bot":
        review["user"]["type"] = "Bot"
    if change == "recycled_login":
        review["user"]["id"] = 123
    if change == "unknown_reviewer":
        review["user"]["login"] = "unknown"
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(selector, fetch=api.__getitem__)


@approval_policy
@pytest.mark.parametrize("state", ["DISMISSED", "CHANGES_REQUESTED"])
def test_later_decisive_review_revokes(api, state):
    reviews = api[PR + "/reviews?per_page=100&page=1"]
    later = copy.deepcopy(reviews[0])
    later.update(id=2, state=state)
    reviews.append(later)
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_comment_does_not_erase_approval(api):
    reviews = api[PR + "/reviews?per_page=100&page=1"]
    later = copy.deepcopy(reviews[0])
    later.update(id=2, state="COMMENTED")
    reviews.append(later)
    verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize(
    "path",
    [".github/workflows/ci.yml", "other.yaml", ".axiom/encoding-manifests/us/x.json"],
)
def test_extra_file_refused(api, path):
    api[PR]["changed_files"] = 3
    api[PR + "/files?per_page=100&page=1"].append({"filename": path, "status": "added"})
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("status", ["modified", "renamed", "removed"])
def test_existing_modules_not_admitted(api, status):
    api[PR + "/files?per_page=100&page=1"][0]["status"] = status
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("mode", ["120000", "100755", "160000"])
def test_symlink_executable_submodule_refused(api, mode):
    api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"][0]["mode"] = mode
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_truncated_tree_refused(api):
    api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["truncated"] = True
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_head_moves_during_query(api):
    count = 0

    def fetch(path):
        nonlocal count
        if path == PR:
            count += 1
            if count == 2:
                changed = copy.deepcopy(api[path])
                changed["head"]["sha"] = BASE
                return changed
        return api[path]

    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=fetch)


def test_dismissal_during_query(api):
    count = 0

    def fetch(path):
        nonlocal count
        if path == PR + "/reviews?per_page=100&page=1":
            count += 1
            if count == 2:
                changed = copy.deepcopy(api[path])
                changed[0]["state"] = "DISMISSED"
                return changed
        return api[path]

    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=fetch)


def test_api_error_fails_closed():
    def fetch(path):
        raise OSError("API unavailable")

    with pytest.raises(OSError):
        verify_reviewed_pr(SELECTOR, fetch=fetch)


def test_revalidate_reads_only_mutable_authority(api):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    requested = []

    def fetch(path):
        requested.append(path)
        return api[path]

    assert revalidate_admission(admission, fetch=fetch) == admission
    assert len(requested) == 4
    assert not any("/contents/" in path or "/git/trees/" in path for path in requested)


@approval_policy
@pytest.mark.parametrize(
    "change", ["dismissed", "head", "main", "base", "closed", "run", "actor", "encoder"]
)
def test_revalidate_rejects_changed_authority(api, change):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    run = api["/repos/TheAxiomFoundation/axiom-encode/actions/runs/12345"]
    if change == "dismissed":
        api[PR + "/reviews?per_page=100&page=1"][0]["state"] = "DISMISSED"
    elif change == "head":
        api[PR]["head"]["sha"] = "f" * 40
    elif change == "main":
        api[ROOT + "/git/ref/heads/main"]["object"]["sha"] = "f" * 40
    elif change == "base":
        api[PR]["base"]["sha"] = "f" * 40
    elif change == "closed":
        api[PR]["state"] = "closed"
    elif change == "run":
        run["status"] = "completed"
    elif change == "actor":
        run["triggering_actor"]["login"] = "someone-else"
    else:
        run["head_sha"] = "f" * 40
    with pytest.raises(AdmissionError):
        revalidate_admission(admission, fetch=api.__getitem__)


def test_stale_merge_base_refused(api):
    api[ROOT + f"/compare/{BASE}...{HEAD}"]["merge_base_commit"]["sha"] = "d" * 40
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_path_now_exists_on_main_despite_added_diff(api):
    api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"] = [{"path": PATH}]
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("hide_in_comparison", [False, True])
def test_mutable_files_cannot_hide_changed_workflow(api, hide_in_comparison):
    workflow = ".github/workflows/ci.yml"
    old = {"path": workflow, "type": "blob", "mode": "100644", "sha": "d" * 40}
    new = {**old, "sha": "e" * 40}
    api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"].append(old)
    api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"].append(new)
    # The pull request's file list names the two unit files only.
    if not hide_in_comparison:
        api[ROOT + f"/compare/{BASE}...{HEAD}"]["files"].append(
            {"filename": workflow, "status": "modified"}
        )
    with pytest.raises(AdmissionError, match="immutable tree delta"):
        receipt = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
        # The reported two-call exploit must fail before a receipt exists.
        # Revalidation deliberately checks mutable authority, not immutable
        # objects already inspected and bound by exact commit IDs.
        revalidate_admission(receipt, fetch=api.__getitem__)


def test_unchanged_leaves_are_not_part_of_the_delta(api):
    unchanged = {
        "path": "unrelated.yaml",
        "type": "blob",
        "mode": "100644",
        "sha": "f" * 40,
    }
    for commit in (BASE, HEAD):
        api[ROOT + f"/git/trees/{commit}?recursive=1"]["tree"].append(unchanged)
    verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("status", ["added", "modified"])
def test_the_derived_index_is_refused(api, status):
    """RuleSpec does not track it; every read agrees on the change here."""
    index = ".axiom/index/provisions_to_rules.json"
    old = {"path": index, "type": "blob", "mode": "100644", "sha": "d" * 40}
    if status == "modified":
        api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"].append(old)
    api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"].append(
        {**old, "sha": "e" * 40}
    )
    api[PR]["changed_files"] = 3
    for files in (
        api[PR + "/files?per_page=100&page=1"],
        api[ROOT + f"/compare/{BASE}...{HEAD}"]["files"],
    ):
        files.append({"filename": index, "status": status})
    with pytest.raises(AdmissionError, match="outside its new module scope"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate",
        "nonobject",
        "bad_sha",
        "truncated_compare",
        "type_change",
        "mode_change",
        "removed",
    ],
)
def test_complete_tree_delta_fails_closed(api, kind):
    tree = api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"]
    if kind == "duplicate":
        tree.append(copy.deepcopy(tree[0]))
    elif kind == "nonobject":
        tree.append(None)
    elif kind == "bad_sha":
        tree.append({"path": "other", "type": "blob", "mode": "100644", "sha": "bad"})
    elif kind == "truncated_compare":
        api[ROOT + f"/compare/{BASE}...{HEAD}"]["files"].pop()
    else:
        old = {"path": "other", "type": "blob", "mode": "100644", "sha": "e" * 40}
        api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"].append(old)
        if kind == "type_change":
            tree.append({**old, "type": "commit", "mode": "160000"})
        elif kind == "mode_change":
            tree.append({**old, "mode": "100755"})
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@approval_policy
def test_actor_regression_detects_removed_independence_guard(api, monkeypatch):
    from axiom_encode import reviewed_pr_admission as module

    source = inspect.getsource(module._approved_reviews)
    guard = '            and reviewer["login"].lower() != selector.actor.lower()\n'
    assert guard in source
    namespace = dict(vars(module))
    exec(
        compile(source.replace(guard, ""), "<actor-guard-mutation>", "exec"), namespace
    )
    monkeypatch.setattr(module, "_approved_reviews", namespace["_approved_reviews"])
    # The negative test must fail when only actor exclusion is removed; a
    # mismatch with the mocked workflow actor must not mask that mutation.
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_independent_owner_approval(api, "actor")


def test_scope_regression_detects_removed_immutable_delta_guard(api, monkeypatch):
    from axiom_encode import reviewed_pr_admission as module

    monkeypatch.setattr(
        module,
        "_require_immutable_delta",
        lambda base, head, files, comparison: module._leaf_entries(head),
    )
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        test_mutable_files_cannot_hide_changed_workflow(api, False)


def test_promotion_wrapper_preserves_contract():
    import json

    from axiom_encode.prepare_signed_backfill import (
        immutable_atomic_source_contract,
        split_atomic_source_input,
    )

    transaction = {
        "schema": "axiom-encode/atomic-source-transaction/v5",
        "source_bundle": [],
        "canonical_refresh_bundle": [],
        "primary_required_test_cases": [],
        "require_complete_source_unit": True,
        "manifest_only_refresh": False,
        "reviewed_candidate_promotion": True,
    }
    wrapper = {
        "schema": "axiom-encode/reviewed-pr-promotion/v1",
        "transaction": transaction,
        "rulespec_pr": 42,
    }
    assert split_atomic_source_input(json.dumps(wrapper))["rulespec_pr"] == 42
    assert immutable_atomic_source_contract(
        json.dumps(wrapper)
    ) == split_atomic_source_input(json.dumps(transaction))
    for injected in ("selector", "approvals", "record", "workflow_commit"):
        forged = {**wrapper, injected: {"approved": True}}
        with pytest.raises(ValueError):
            split_atomic_source_input(json.dumps(forged))
    for invalid in [False, 0, -1, "42", None]:
        wrapper["rulespec_pr"] = invalid
        with pytest.raises(ValueError):
            split_atomic_source_input(json.dumps(wrapper))
    wrapper["rulespec_pr"] = 42
    transaction["reviewed_candidate_promotion"] = False
    with pytest.raises(ValueError):
        split_atomic_source_input(json.dumps(wrapper))


# --- #2301: admission by enrolled-owner dispatch, no approval -----------------


def _actor(api):
    return api[RUN]["triggering_actor"]


def test_constant_alone_decides_whether_an_approval_is_required(api, approval_required):
    api[REVIEWS].clear()
    if approval_required:
        with pytest.raises(AdmissionError, match="lacks an independent"):
            verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    else:
        assert verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)[
            "admission_basis"
        ] == ("owner_dispatch")


@pytest.mark.parametrize("value", [None, 0, "", "False", 1])
def test_only_exactly_false_drops_the_approval(api, monkeypatch, value):
    monkeypatch.setattr(admission_module, "OWNER_APPROVAL_REQUIRED", value)
    api[REVIEWS].clear()
    with pytest.raises(AdmissionError, match="lacks an independent"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_shipped_policy_is_admission_without_owner_approval():
    source = inspect.getsource(admission_module)
    assert "\nOWNER_APPROVAL_REQUIRED: Final[bool] = False\n" in source


@dispatch_policy
def test_owner_dispatch_admission_names_its_basis_and_dispatcher(api):
    # No review at all, and the dispatching owner is also the PR author.
    api[REVIEWS].clear()
    assert api[PR]["user"]["id"] == PAVEL["id"]
    result = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert set(result) == {
        "schema",
        "workflow_commit",
        "selector",
        "admission_basis",
        "dispatcher",
        "record",
    }
    assert result["schema"] == "axiom-encode/live-reviewed-pr-admission/v2"
    assert result["admission_basis"] == "owner_dispatch"
    assert result["dispatcher"] == DISPATCHER
    assert result["record"]["purpose"] == (
        "Enrolled signing-owner dispatch of the protected signing run; no "
        "owner approval of the RuleSpec PR; new-module promotion only."
    )
    assert result["record"]["binding"]["rulespec_path"] == PATH


def _other_writer(api, **actor):
    api[RUN]["triggering_actor"] = {
        "id": 999,
        "login": "other-writer",
        "type": "User",
        **actor,
    }
    return replace(SELECTOR, actor=api[RUN]["triggering_actor"]["login"])


def test_non_owner_dispatcher_lands_only_with_an_owner_approval(api, approval_required):
    selector = _other_writer(api)
    if approval_required:
        assert verify_reviewed_pr(selector, fetch=api.__getitem__)["approvals"]
    else:
        # Max's exact-head approval is present and does not help.
        with pytest.raises(AdmissionError, match="enrolled signing owner"):
            verify_reviewed_pr(selector, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize(
    "change",
    [
        {"id": 123},  # recycled login
        {"id": 6076111},  # another owner's id under this login
        {"id": "110687043"},
        {"id": 110687043.0},
        {"id": True},
        {"id": None},
        {"type": "Bot"},
        {"type": "Organization"},
        {"type": None},
    ],
    ids=str,
)
def test_owner_dispatcher_identity_must_verify(api, change):
    _actor(api).update(change)
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize("missing", ["id", "type"])
def test_dispatcher_that_cannot_be_verified_is_refused(api, missing):
    del _actor(api)[missing]
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize("actor", [None, "PavelMakarchuk", []])
def test_dispatcher_object_absent_is_refused(api, actor):
    api[RUN]["triggering_actor"] = actor
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
def test_renamed_owner_login_is_refused(api):
    # The enrolled id under a login that is not the enrolled login.
    selector = _other_writer(api, id=PAVEL["id"])
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        verify_reviewed_pr(selector, fetch=api.__getitem__)


def test_enrolled_dispatcher_binds_the_selector_actor(api):
    # The helper does not rely on its caller's login comparison.
    selector = replace(SELECTOR, actor="MaxGhenis")
    assert admission_module._enrolled_dispatcher(api[RUN], SELECTOR) == DISPATCHER
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        admission_module._enrolled_dispatcher(api[RUN], selector)


def test_enrolled_dispatcher_checks_the_login_of_the_live_actor(api):
    # The enrolled id under another login, while the selector names the owner.
    _actor(api)["login"] = "renamed-account"
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        admission_module._enrolled_dispatcher(api[RUN], SELECTOR)


def test_enrolled_dispatcher_reads_the_triggering_actor_not_the_first_actor(api):
    # An owner started the run; another account with a recycled login re-ran it.
    api[RUN]["actor"] = {**PAVEL, "type": "User"}
    _actor(api)["id"] = 999
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        admission_module._enrolled_dispatcher(api[RUN], SELECTOR)


@approval_policy
def test_revalidate_rejects_a_different_approval(api):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    again = copy.deepcopy(api[REVIEWS][0])
    again["id"] = 2
    api[REVIEWS].append(again)
    with pytest.raises(AdmissionError, match="differs from provisioned"):
        revalidate_admission(admission, fetch=api.__getitem__)


@dispatch_policy
def test_rerun_by_a_non_owner_is_refused(api):
    # GitHub reports the account that re-ran as the triggering actor.
    api[RUN]["actor"] = {**PAVEL, "type": "User"}
    selector = _other_writer(api)
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        verify_reviewed_pr(selector, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize(
    "reviewer",
    [
        {"id": 6076111, "login": "MaxGhenis", "type": "User"},
        {"id": 555, "login": "outside-reader", "type": "User"},
        {"id": 110687043, "login": "PavelMakarchuk", "type": "User"},
    ],
    ids=["other-owner", "any-account", "dispatcher"],
)
def test_changes_requested_still_refuses_owner_dispatch(api, reviewer):
    api[REVIEWS][:] = [
        {"id": 7, "state": "CHANGES_REQUESTED", "commit_id": BASE, "user": reviewer}
    ]
    with pytest.raises(AdmissionError, match="unresolved changes requested"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize("state", ["APPROVED", "DISMISSED"])
def test_veto_ends_when_its_reviewer_withdraws_it(api, state):
    reviewer = {"id": 555, "login": "outside-reader", "type": "User"}
    api[REVIEWS][:] = [
        {"id": 7, "state": "CHANGES_REQUESTED", "commit_id": HEAD, "user": reviewer},
        {"id": 8, "state": state, "commit_id": HEAD, "user": reviewer},
    ]
    assert (
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)["dispatcher"] == DISPATCHER
    )


@dispatch_policy
@pytest.mark.parametrize("state", ["DISMISSED", "COMMENTED", "PENDING"])
def test_owner_dispatch_needs_no_approval(api, state):
    api[REVIEWS][0]["state"] = state
    assert (
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)["dispatcher"] == DISPATCHER
    )


def test_unknown_review_state_refuses_under_both_policies(api):
    api[REVIEWS].append(
        {"id": 9, "state": "SUPERSEDED", "user": {"id": 555, "login": "x"}}
    )
    with pytest.raises(AdmissionError, match="unknown review state"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
def test_owner_dispatch_revalidation_reads_only_mutable_authority(api):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    requested = []

    def fetch(path):
        requested.append(path)
        return api[path]

    assert revalidate_admission(admission, fetch=fetch) == admission
    assert requested == [RUN, PR, ROOT + "/git/ref/heads/main", REVIEWS]
    # The approval is not this admission's authority: its dismissal is no change.
    api[REVIEWS][0]["state"] = "DISMISSED"
    assert revalidate_admission(admission, fetch=api.__getitem__) == admission


@dispatch_policy
@pytest.mark.parametrize(
    "change",
    [
        "changes_requested",
        "head",
        "main",
        "base",
        "closed",
        "run",
        "actor",
        "actor_id",
        "actor_type",
        "actor_unverifiable",
        "encoder",
    ],
)
def test_owner_dispatch_revalidation_rejects_changed_authority(api, change):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    run = api[RUN]
    if change == "changes_requested":
        api[REVIEWS].append(
            {
                "id": 9,
                "state": "CHANGES_REQUESTED",
                "user": {"id": 555, "login": "outside-reader", "type": "User"},
            }
        )
    elif change == "head":
        api[PR]["head"]["sha"] = "f" * 40
    elif change == "main":
        api[ROOT + "/git/ref/heads/main"]["object"]["sha"] = "f" * 40
    elif change == "base":
        api[PR]["base"]["sha"] = "f" * 40
    elif change == "closed":
        api[PR]["state"] = "closed"
    elif change == "run":
        run["status"] = "completed"
    elif change == "actor":
        run["triggering_actor"]["login"] = "someone-else"
    elif change == "actor_id":
        run["triggering_actor"]["id"] = 123
    elif change == "actor_type":
        run["triggering_actor"]["type"] = "Bot"
    elif change == "actor_unverifiable":
        del run["triggering_actor"]["id"]
    else:
        run["head_sha"] = "f" * 40
    with pytest.raises(AdmissionError):
        revalidate_admission(admission, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize(
    "dispatcher",
    [
        {"login": "MaxGhenis", "actor_id": 6076111, "triggering_actor_id": 6076111},
        {**DISPATCHER, "login": "MaxGhenis"},
        {**DISPATCHER, "actor_id": 6076111},
        {**DISPATCHER, "triggering_actor_id": 6076111},
        {"login": "PavelMakarchuk", "triggering_actor_id": 110687043},
        PAVEL,
        None,
    ],
)
def test_revalidation_compares_the_recorded_dispatcher(api, dispatcher):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    admission["dispatcher"] = dispatcher
    with pytest.raises(AdmissionError, match="dispatching owner changed"):
        revalidate_admission(admission, fetch=api.__getitem__)


def _no_fetch(path):
    raise AssertionError("a refused record must not reach GitHub: " + path)


@pytest.mark.parametrize(
    "basis", ["owner_waiver", "", "OWNER_DISPATCH", None, 0, ["owner_dispatch"]]
)
def test_unknown_admission_basis_is_refused(api, basis):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    admission["admission_basis"] = basis
    with pytest.raises(AdmissionError, match="unknown admission basis"):
        revalidate_admission(admission, fetch=_no_fetch)


def test_admission_without_a_basis_is_refused(api):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    del admission["admission_basis"]
    with pytest.raises(AdmissionError, match="unknown admission basis"):
        revalidate_admission(admission, fetch=_no_fetch)


def test_basis_must_be_the_policy_in_force(api, approval_required, monkeypatch):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert revalidate_admission(admission, fetch=api.__getitem__) == admission
    monkeypatch.setattr(
        admission_module, "OWNER_APPROVAL_REQUIRED", not approval_required
    )
    with pytest.raises(AdmissionError, match="not the policy in force"):
        revalidate_admission(admission, fetch=_no_fetch)


def test_basis_and_evidence_field_must_agree(api, approval_required):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    own, other = (
        ("approvals", "dispatcher")
        if approval_required
        else ("dispatcher", "approvals")
    )
    swapped = {key: value for key, value in admission.items() if key != own}
    for forged in (
        {**admission, other: []},  # both evidence fields
        {**swapped, other: []},  # the other basis's field, empty
        swapped,  # no evidence field
        {**admission, "schema": "axiom-encode/live-reviewed-pr-admission/v1"},
        {**admission, "extra": True},
    ):
        with pytest.raises(AdmissionError, match="invalid provisioned admission"):
            revalidate_admission(forged, fetch=_no_fetch)


@approval_policy
def test_pre_basis_record_shape_is_refused(api):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    legacy = {
        **{key: value for key, value in admission.items() if key != "admission_basis"},
        "schema": "axiom-encode/live-reviewed-pr-admission/v1",
    }
    with pytest.raises(AdmissionError, match="unknown admission basis"):
        revalidate_admission(legacy, fetch=_no_fetch)


# --- review round 1 -----------------------------------------------------------


def _max_account():
    return {"id": 6076111, "login": "MaxGhenis", "type": "User"}


@dispatch_policy
@pytest.mark.parametrize(
    "run_actor",
    [
        {"id": 999, "login": "other-writer", "type": "User"},
        {"id": 999, "login": "PavelMakarchuk", "type": "User"},
        {"id": 6076111, "login": "MaxGhenis", "type": "User"},
        {"id": 110687043, "login": "PavelMakarchuk", "type": "Bot"},
        {"id": 110687043, "login": "PavelMakarchuk"},
        {"login": "PavelMakarchuk", "type": "User"},
        {"id": "110687043", "login": "PavelMakarchuk", "type": "User"},
        "PavelMakarchuk",
        None,
    ],
    ids=str,
)
def test_owner_rerun_of_a_run_that_another_account_dispatched_is_refused(
    api, run_actor
):
    # ``actor`` chose the inputs; ``triggering_actor`` is the enrolled owner.
    api[RUN]["actor"] = run_actor
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
@pytest.mark.parametrize(
    "writer",
    [
        {"id": 999, "login": "other-writer", "type": "User"},
        {"id": 6076111, "login": "other-writer", "type": "User"},
        {"id": 999, "login": "MaxGhenis", "type": "User"},
    ],
    ids=["not-enrolled", "enrolled-id-other-login", "enrolled-login-other-id"],
)
def test_one_account_that_is_not_enrolled_in_both_run_fields_is_refused(api, writer):
    # Both run accounts and the selector agree, so only the enrolment rule
    # stands between this account and an admission.
    api[RUN]["actor"] = dict(writer)
    api[RUN]["triggering_actor"] = dict(writer)
    selector = replace(SELECTOR, actor=writer["login"])
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        verify_reviewed_pr(selector, fetch=api.__getitem__)
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        admission_module._enrolled_dispatcher(api[RUN], selector)


@dispatch_policy
def test_revalidation_refuses_one_unenrolled_account_in_both_run_fields(api):
    import json

    admission = json.loads(
        json.dumps(verify_reviewed_pr(SELECTOR, fetch=api.__getitem__))
    )
    writer = {"id": 999, "login": "other-writer", "type": "User"}
    api[RUN]["actor"] = dict(writer)
    api[RUN]["triggering_actor"] = dict(writer)
    # A record forged to agree with the live run does not help either.
    forged = copy.deepcopy(admission)
    forged["selector"]["actor"] = writer["login"]
    assert forged["dispatcher"]["login"] == "PavelMakarchuk"
    forged["dispatcher"] = {
        "login": writer["login"],
        "actor_id": writer["id"],
        "triggering_actor_id": writer["id"],
    }
    for candidate in (admission, forged):
        with pytest.raises(AdmissionError):
            revalidate_admission(candidate, fetch=api.__getitem__)


@dispatch_policy
def test_run_without_an_actor_field_is_refused(api):
    del api[RUN]["actor"]
    with pytest.raises(AdmissionError, match="run actor"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
def test_run_without_a_triggering_actor_does_not_fall_back_to_the_actor(api):
    del api[RUN]["triggering_actor"]
    with pytest.raises(AdmissionError, match="triggering actor"):
        admission_module._enrolled_dispatcher(api[RUN], SELECTOR)


@approval_policy
def test_approval_policy_does_not_read_the_run_actor(api):
    # The rule in force before #2301: any account may have dispatched.
    api[RUN]["actor"] = {"id": 999, "login": "other-writer", "type": "User"}
    assert verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)["approvals"]


@dispatch_policy
@pytest.mark.parametrize("field", ["actor", "triggering_actor"])
def test_revalidation_rereads_both_run_accounts(api, field):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    api[RUN][field]["id"] = 999
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        revalidate_admission(admission, fetch=api.__getitem__)


def test_logins_are_compared_exactly(api):
    lower = "pavelmakarchuk"
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        admission_module._enrolled_dispatcher(api[RUN], replace(SELECTOR, actor=lower))
    for field in ("actor", "triggering_actor"):
        run = copy.deepcopy(api[RUN])
        run[field]["login"] = lower
        with pytest.raises(AdmissionError, match="enrolled signing owner"):
            admission_module._enrolled_dispatcher(run, SELECTOR)
    run = copy.deepcopy(api[RUN])
    run["actor"]["login"] = run["triggering_actor"]["login"] = lower
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        admission_module._enrolled_dispatcher(run, replace(SELECTOR, actor=lower))


@dispatch_policy
def test_revalidation_of_a_record_read_back_from_json(api):
    # Production reads the record from the runtime attestation file.
    import json

    admission = json.loads(
        json.dumps(verify_reviewed_pr(SELECTOR, fetch=api.__getitem__))
    )
    assert admission["admission_basis"] is not admission_module.BASIS_OWNER_DISPATCH
    assert revalidate_admission(admission, fetch=api.__getitem__) == admission
    api[RUN]["triggering_actor"]["id"] = 999
    with pytest.raises(AdmissionError, match="enrolled signing owner"):
        revalidate_admission(admission, fetch=api.__getitem__)
    api[RUN]["triggering_actor"]["id"] = PAVEL["id"]
    admission["dispatcher"]["actor_id"] = 6076111
    with pytest.raises(AdmissionError, match="dispatching owner changed"):
        revalidate_admission(admission, fetch=api.__getitem__)


def _comments(count):
    return [
        {
            "id": number,
            "state": "COMMENTED",
            "user": {"id": 555, "login": "outside-reader", "type": "User"},
        }
        for number in range(100, 100 + count)
    ]


@dispatch_policy
@pytest.mark.parametrize("stage", ["admission", "revalidation"])
def test_changes_requested_on_the_second_review_page_refuses(api, stage):
    veto = {
        "id": 500,
        "state": "CHANGES_REQUESTED",
        "user": {"id": 777, "login": "second-page", "type": "User"},
    }
    api[REVIEWS][:] = _comments(100)
    api[PR + "/reviews?per_page=100&page=2"] = []
    if stage == "admission":
        api[PR + "/reviews?per_page=100&page=2"] = [veto]
        with pytest.raises(AdmissionError, match="unresolved changes requested"):
            verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
        return
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert revalidate_admission(admission, fetch=api.__getitem__) == admission
    api[PR + "/reviews?per_page=100&page=2"] = [veto]
    with pytest.raises(AdmissionError, match="unresolved changes requested"):
        revalidate_admission(admission, fetch=api.__getitem__)


def test_review_order_is_by_review_id_not_by_api_order(api):
    reviewer = {"id": 555, "login": "outside-reader", "type": "User"}
    api[REVIEWS].extend(
        [
            {"id": 9, "state": "CHANGES_REQUESTED", "user": reviewer},
            {"id": 8, "state": "APPROVED", "commit_id": HEAD, "user": reviewer},
        ]
    )
    with pytest.raises(AdmissionError, match="unresolved changes requested"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("bad", [None, 0, -1, True, "7", 7.0], ids=repr)
@pytest.mark.parametrize("where", ["review", "reviewer"])
def test_review_with_a_malformed_identity_refuses(api, where, bad):
    veto = {
        "id": 7,
        "state": "CHANGES_REQUESTED",
        "user": {"id": 555, "login": "outside-reader", "type": "User"},
    }
    if where == "review":
        veto["id"] = bad
    else:
        veto["user"]["id"] = bad
    api[REVIEWS].append(veto)
    with pytest.raises(AdmissionError, match="identity is malformed"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("key", ["id", "user"])
def test_review_without_an_identity_refuses(api, key):
    del api[REVIEWS][0][key]
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
def test_an_approval_without_a_reviewer_id_cannot_hide_a_veto(api):
    # Reviewer probe: two reviewers with no id collided on one key.
    api[REVIEWS][:] = [
        {"id": 7, "state": "CHANGES_REQUESTED", "user": {"login": "first"}},
        {"id": 8, "state": "APPROVED", "commit_id": HEAD, "user": {"login": "second"}},
    ]
    with pytest.raises(AdmissionError, match="identity is malformed"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
def test_a_veto_without_a_review_id_cannot_lose_to_an_earlier_approval(api):
    # Reviewer probe: a missing review id sorted first.
    reviewer = {"id": 555, "login": "outside-reader", "type": "User"}
    api[REVIEWS][:] = [
        {"id": 7, "state": "APPROVED", "commit_id": HEAD, "user": reviewer},
        {"state": "CHANGES_REQUESTED", "user": reviewer},
    ]
    with pytest.raises(AdmissionError, match="identity is malformed"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@dispatch_policy
def test_malformed_review_refuses_at_revalidation(api):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    api[REVIEWS].append({"state": "COMMENTED", "user": {"id": 555, "login": "x"}})
    with pytest.raises(AdmissionError, match="identity is malformed"):
        revalidate_admission(admission, fetch=api.__getitem__)


# --- the candidate source pin (signing run 45328443323) ---


def _primary(block: str, *, head: str = "format: rulespec/v1\nmodule:\n") -> bytes:
    return (head + block + "rules: []\n").encode()


BOUND_BLOCK = (
    "  source_verification:\n"
    f"    corpus_citation_path: {SELECTOR.citation}\n"
    f"    source_sha256: {PIN}\n"
)


def test_admission_refuses_a_candidate_without_the_pin_and_names_the_command(api):
    _set_primary(
        api,
        _primary(
            f"  source_verification:\n    corpus_citation_path: {SELECTOR.citation}\n"
        ),
    )
    with pytest.raises(AdmissionError) as caught:
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    message = str(caught.value)
    assert "source_sha256` is missing" in message
    assert "axiom-encode bind-source-verification" in message
    assert admission_module.SOURCE_PIN_COMMAND in message


@pytest.mark.parametrize(
    "block, detail",
    [
        ("  summary: x\n", "no `module.source_verification` block"),
        (
            f"  source_verification:\n    source_sha256: {PIN}\n",
            "corpus_citation_path` is missing",
        ),
        (
            "  source_verification:\n"
            f"    corpus_citation_path: us-az/manual/other\n    source_sha256: {PIN}\n",
            "not the promotion citation",
        ),
        (
            BOUND_BLOCK.replace(PIN, PIN[:-1]),
            "not 64 lowercase hex",
        ),
        (BOUND_BLOCK.replace(PIN, PIN.upper()), "not 64 lowercase hex"),
        (BOUND_BLOCK.replace(PIN, "1" * 64), "not a plain string"),
        (BOUND_BLOCK.replace(PIN, PIN + " extra"), "plain block form"),
        (BOUND_BLOCK + f"    source_sha256: {PIN}\n", "no duplicate key"),
        (BOUND_BLOCK + "    nested:\n      key: value\n", "plain block form"),
        # One column short of the block's entries: not a key of the block.
        (
            BOUND_BLOCK.replace("    source_sha256", "   xsource_sha256"),
            "plain block form",
        ),
        (BOUND_BLOCK.replace(PIN, "&a " + PIN), "plain block form"),
        (BOUND_BLOCK.replace(PIN, "!!str " + PIN), "plain block form"),
        (BOUND_BLOCK.replace(PIN, "|\n      " + PIN), "not a plain string"),
        (BOUND_BLOCK.replace("    source", "\tsource"), "indented with tabs"),
        (BOUND_BLOCK.replace("    source", "    \tsource"), "plain block form"),
        ("  \tsummary: x\n" + BOUND_BLOCK, "indented with tabs"),
        (
            "  source_verification: {corpus_citation_path: "
            f"{SELECTOR.citation}, source_sha256: {PIN}}}\n",
            "not a single plain block mapping",
        ),
        (BOUND_BLOCK + BOUND_BLOCK, "not a single plain block mapping"),
        (
            BOUND_BLOCK.replace("source_verification:", "source_verification: &a"),
            "an anchor, an alias or a tag",
        ),
        (
            BOUND_BLOCK.replace("source_verification:", '"source_verification":'),
            "not a plain `name:` key",
        ),
        ("  source_verification:\n  summary: x\n", "is empty"),
        ("  <<: *base\n" + BOUND_BLOCK, "an anchor, an alias or a tag"),
        ("  <<:\n    a: 1\n" + BOUND_BLOCK, "a merge key"),
        (" odd: 1\n".join(["  summary: x\n", BOUND_BLOCK]), "indented evenly"),
    ],
)
def test_admission_refuses_a_missing_or_malformed_pin(api, block, detail):
    _set_primary(api, _primary(block))
    with pytest.raises(AdmissionError) as caught:
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert detail in str(caught.value)
    assert "bind-source-verification" in str(caught.value)


@pytest.mark.parametrize(
    "raw, detail",
    [
        (b"\xff\xfe", "not UTF-8"),
        (_primary(BOUND_BLOCK).replace(b"\n", b"\r"), "line break"),
        (b"---\n" + _primary(BOUND_BLOCK), "document marker"),
        (b"\xef\xbb\xbf" + _primary(BOUND_BLOCK), "byte order mark"),
        (_primary(BOUND_BLOCK, head="format: rulespec/v1\n"), "no top-level plain"),
        (_primary(BOUND_BLOCK) + _primary(BOUND_BLOCK), "`module` occurs twice"),
        (
            _primary("", head="module: {source_verification: {}}\n"),
            "`module:` is not a plain block mapping",
        ),
        (_primary("", head="module:\n"), "`module` is empty"),
        (_primary("\tsummary: x\n" + BOUND_BLOCK, head="module:\n  a: 1\n"), "tabs"),
    ],
)
def test_the_strict_reader_refuses_every_other_file_shape(raw, detail):
    with pytest.raises(AdmissionError) as caught:
        admission_module.require_candidate_source_pin(raw, SELECTOR.citation)
    assert detail in str(caught.value)


@pytest.mark.parametrize(
    "block",
    [
        BOUND_BLOCK,
        BOUND_BLOCK.replace("\n", "\r\n"),
        BOUND_BLOCK.replace(PIN, f"'{PIN}'  # pinned"),
        BOUND_BLOCK.replace(SELECTOR.citation, f'"{SELECTOR.citation}"'),
        "  summary: |-\n    source_verification: not a key\n\n  # note\n" + BOUND_BLOCK,
        "      source_verification:\n"
        f"          # lead\n          source_sha256:   {PIN}\n"
        f"          corpus_citation_path: {SELECTOR.citation}\n",
    ],
)
def test_the_strict_reader_accepts_the_plain_block_form(block):
    raw = _primary(block, head="format: rulespec/v1\n# c\nmodule:\n")
    assert admission_module.read_candidate_source_pin(raw) == (SELECTOR.citation, PIN)
    admission_module.require_candidate_source_pin(raw, SELECTOR.citation)


def test_the_pin_check_is_the_only_change_to_admission_for_a_pinned_candidate(
    api, monkeypatch
):
    """Differential: with the check switched off the admission is the same."""
    with_check = verify_reviewed_pr(SELECTOR, fetch=copy.deepcopy(api).__getitem__)
    monkeypatch.setattr(
        admission_module, "require_candidate_source_pin", lambda raw, citation: None
    )
    without_check = verify_reviewed_pr(SELECTOR, fetch=copy.deepcopy(api).__getitem__)
    assert with_check == without_check
    assert with_check["record"]["binding"] == {
        "citation": SELECTOR.citation,
        "rulespec_path": PATH,
        "rulespec_sha256": hashlib.sha256(PRIMARY).hexdigest(),
        "companion_sha256": hashlib.sha256(
            _fixture_bytes(SELECTOR.companion)
        ).hexdigest(),
    }


def test_the_pin_check_reads_the_primary_and_not_the_companion(api, monkeypatch):
    seen = []
    monkeypatch.setattr(
        admission_module,
        "require_candidate_source_pin",
        lambda raw, citation: seen.append((raw, citation)),
    )
    verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert seen == [(PRIMARY, SELECTOR.citation)]


def test_the_admission_module_stays_standard_library_only():
    source = inspect.getsource(admission_module)
    assert "import yaml" not in source
    assert "from axiom_encode" not in source and "from ." not in source
    assert "__import__" not in source and "importlib" not in source


# --- the reader agrees with a YAML parser or refuses (review round 1) ---

GOOD = _primary(BOUND_BLOCK)
OTHER = "    corpus_citation_path: us-az/manual/other\n"


@pytest.mark.parametrize(
    "raw",
    [
        # A second top-level key that YAML reads as `module` replaces the block.
        GOOD + b'"modul\\x65":\n  source_verification:\n' + OTHER.encode(),
        GOOD + b"? module\n: source_verification:\n" + OTHER.encode(),
        GOOD + b"!!str module:\n  status: x\n",
        GOOD + b"&a module:\n  status: x\n",
        GOOD + b"'module':\n  status: x\n",
        GOOD + b"{module: {status: x}}\n",
        # A second key under `module` that YAML reads as `source_verification`.
        _primary(BOUND_BLOCK + '  "source_verificatio\\x6e":\n' + OTHER),
        _primary(BOUND_BLOCK + "  !!str source_verification:\n" + OTHER),
        _primary(BOUND_BLOCK + "  ? source_verification\n  :" + OTHER.lstrip(" ")),
        # The block sits inside a scalar: YAML reads no block at all.
        _primary('  summary: "x\n' + BOUND_BLOCK + '  y"\n'),
        _primary("  summary: 'x\n" + BOUND_BLOCK + "  y'\n"),
        _primary("  summary: |\n  " + BOUND_BLOCK.replace("\n", "\n  ")),
        _primary(BOUND_BLOCK, head='doc: "x\nmodule:\n').replace(
            b"rules: []", b'  y"\nrules: []'
        ),
        _primary("  deferred:\n    - reason: 'x\n" + BOUND_BLOCK + "      y'\n"),
        _primary("  list: [a,\n" + BOUND_BLOCK + "  b]\n"),
        # The pin line continues: YAML reads a longer value.
        _primary(BOUND_BLOCK + "      extra\n"),
        _primary(BOUND_BLOCK.replace("    source_sha256", "     source_sha256")),
        # An anchored block reused by an alias, a tag on the mapping.
        _primary("  base: &b\n    a: 1\n" + BOUND_BLOCK + "  other: *b\n"),
        _primary(
            BOUND_BLOCK.replace("source_verification:", "source_verification: !!map")
        ),
        # One quoted scalar from the first line to the last: no module at all.
        b"doc: 'x\nmodule:\n" + BOUND_BLOCK.encode() + b"rules: []'\n",
        # A quote inside a flow sequence hides the block up to `"]`.
        _primary('  x: ["a\n' + BOUND_BLOCK + '  b: 1 # "]\n'),
        # A key before `module` that YAML also reads as `module`.
        b'"modul\\x65":\n  status: x\n' + GOOD,
        b"? module\n: {}\n" + GOOD,
        # Text after a quoted scalar that closed on a later line.
        _primary("  summary: 'a\n    b' trailing\n" + BOUND_BLOCK),
        # A tagged or anchored key deeper in `module`.
        _primary("  nested:\n    &a k: 1\n" + BOUND_BLOCK),
        _primary("  nested:\n    !!str k: 1\n" + BOUND_BLOCK),
        # A root mapping that starts indented and then dedents is not YAML.
        b" module:\n" + GOOD,
        b"# c\n\n  format: x\n" + GOOD,
        # NEL is a line break for a YAML parser.
        _primary(BOUND_BLOCK).replace(b"\nrules", "\u0085rules".encode()),
    ],
)
def test_the_reader_refuses_what_a_yaml_parser_could_read_differently(raw):
    with pytest.raises(AdmissionError):
        admission_module.require_candidate_source_pin(raw, SELECTOR.citation)


@pytest.mark.parametrize(
    "block",
    [
        # The shapes of the encoder's own YAML dump: list items at the key
        # column, and a quoted scalar that continues over lines.
        '  deferred_outputs:\n  - output: x\n    reason: \'it is "q" and\n'
        "      source_verification: text '\n" + BOUND_BLOCK,
        "  summary: 'a\n\n    b: c'\n" + BOUND_BLOCK,
        '  summary: "a \\"q\\" \\\n    b"\n' + BOUND_BLOCK,
        "  summary: plain text\n    continued 'here\n" + BOUND_BLOCK,
        # A double-quoted scalar may continue at the key column.
        '  summary: "a\n  b"\n' + BOUND_BLOCK,
        # Block scalar text is not lexed: an open quote there opens nothing.
        "  summary: |-\n    \"unclosed quote text\n    it's\n" + BOUND_BLOCK,
        # `''` inside a single-quoted scalar is one quote character.
        "  summary: 'it''s fine'\n" + BOUND_BLOCK,
        '  summary: "a \\" b"\n' + BOUND_BLOCK,
        # A continuation line of a plain scalar may start with a quote.
        "  summary: plain\n    'here and\n    \"there\n" + BOUND_BLOCK,
        "  summary: >-\n    source_verification:\n      source_sha256: x\n"
        + BOUND_BLOCK,
        "  flags: [a, b]\n  empty: {}\n" + BOUND_BLOCK + "    note: true\n",
    ],
)
def test_the_reader_follows_scalars_over_lines_and_agrees_with_yaml(block):
    import yaml

    raw = _primary(block).replace(b"rules: []", b"rules:\n- name: r\n  x: 1")
    parsed = yaml.safe_load(raw)["module"]["source_verification"]
    assert (parsed["corpus_citation_path"], parsed["source_sha256"]) == (
        SELECTOR.citation,
        PIN,
    )
    assert admission_module.read_candidate_source_pin(raw) == (SELECTOR.citation, PIN)


@pytest.mark.parametrize(
    "value, plain",
    [
        ("us-az/manual/x", True),
        ("3f" * 32, True),
        ("1" * 64, False),
        ("12e" + "4" * 61, False),
        ("1.e3", False),
        ("1.5e3", False),
        ("0o17", False),
        ("0x1f", False),
        ("1_000", False),
        ("1:30", False),
        (".inf", False),
        ("-.5", False),
        ("true", False),
        ("Yes", False),
        ("null", False),
        ("~", False),
        ("a b", False),
        ("a#b", False),
    ],
)
def test_plain_scalar_is_string(value, plain):
    assert admission_module.plain_scalar_is_string(value) is plain


def test_a_refusal_carries_its_detail_and_says_plain_block_form():
    with pytest.raises(AdmissionError) as caught:
        admission_module.require_candidate_source_pin(
            b"---\n" + GOOD, SELECTOR.citation
        )
    assert caught.value.detail.startswith("the module has a byte order mark")
    assert "must be in the plain block form" in str(caught.value)
    assert "rewrite the block by hand" in str(caught.value)


# --- a revalidation whose reads waited is read once more -------------------


def _waiting_fetch(api, monkeypatch, waits):
    """A fetch whose n-th read adds ``waits[n]`` seconds of retry sleep."""
    monkeypatch.setattr(admission_module._reset_waits, "waited", 0.0)
    requested = []

    def fetch(path):
        waited = waits.get(len(requested), 0.0)
        requested.append(path)
        admission_module._reset_waits.waited += waited
        return api[path]

    return fetch, requested


def test_a_revalidation_that_waited_is_read_again_from_the_start(
    api, monkeypatch, capsys
):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    fetch, requested = _waiting_fetch(api, monkeypatch, {1: 30.0})
    assert revalidate_admission(admission, fetch=fetch) == admission
    assert len(requested) == 8 and requested[:4] == requested[4:]
    assert "reads waited 30s; reading all of it again" in capsys.readouterr().err


def test_a_revalidation_restarts_at_most_once(api, monkeypatch):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    # The second pass waited too: no third pass, and no result.
    fetch, requested = _waiting_fetch(api, monkeypatch, {1: 30.0, 6: 30.0, 9: 0.0})
    with pytest.raises(AdmissionError, match="could not be taken at one moment"):
        revalidate_admission(admission, fetch=fetch)
    assert len(requested) == 8


def test_a_short_wait_in_the_second_revalidation_is_accepted(api, monkeypatch):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    fetch, requested = _waiting_fetch(api, monkeypatch, {1: 30.0, 6: 5.0})
    assert revalidate_admission(admission, fetch=fetch) == admission
    assert len(requested) == 8


class _LimitedOnce:
    """The real ``github_json`` over the fixture: chosen reads answer 429 once."""

    def __init__(self, api, monkeypatch, limited_reads, retry_after="30"):
        self.api, self.limited, self.retry_after = api, set(limited_reads), retry_after
        self.requests, self.sleeps = [], []
        module = admission_module
        monkeypatch.setattr(module.urllib.request, "build_opener", lambda *h: self)
        self.during_sleep = None
        monkeypatch.setattr(module.time, "sleep", self.sleep)
        monkeypatch.setattr(module, "_jitter_seconds", lambda: 0.0)
        monkeypatch.setattr(module._reset_waits, "waited", 0.0)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        if self.during_sleep is not None:
            self.during_sleep()

    def open(self, request, timeout):
        import email.message
        import io
        import json
        import urllib.error

        index = len(self.requests)
        self.requests.append(request.full_url)
        if index in self.limited:
            headers = email.message.Message()
            headers["Retry-After"] = self.retry_after
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", headers, io.BytesIO(b"{}")
            )
        path = request.full_url.removeprefix("https://api.github.com")
        raw = json.dumps(self.api[path]).encode()

        class Answer(io.BytesIO):
            status = 200

        return Answer(raw)


def test_a_rate_limited_read_restarts_the_real_revalidation(api, monkeypatch, capsys):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _LimitedOnce(api, monkeypatch, {2})
    # No ``fetch``: the reads go through ``github_json`` and its own accounting.
    assert revalidate_admission(admission) == admission
    assert world.sleeps == [30.0] and admission_module._reset_waits.waited == 30.0
    # Pass 1: four reads, one of them twice. Pass 2: the same four reads.
    assert len(world.requests) == 9
    assert world.requests[2] == world.requests[3]
    assert world.requests[:2] + world.requests[3:5] == world.requests[5:]
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2 and "HTTP 429" in err[0] and "retry in 30s" in err[0]
    assert err[1].endswith("reads waited 30s; reading all of it again")


def test_a_short_real_wait_does_not_restart_the_revalidation(api, monkeypatch):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _LimitedOnce(api, monkeypatch, {0, 3}, retry_after="2")
    assert revalidate_admission(admission) == admission
    assert world.sleeps == [2.0, 2.0] and len(world.requests) == 6


def test_rate_limits_in_both_real_passes_refuse_the_revalidation(api, monkeypatch):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _LimitedOnce(api, monkeypatch, {1, 7})
    with pytest.raises(AdmissionError, match="could not be taken at one moment"):
        revalidate_admission(admission)
    assert world.sleeps == [30.0, 30.0] and len(world.requests) == 10


def test_a_short_wait_does_not_restart_a_revalidation(api, monkeypatch, capsys):
    assert admission_module._REVALIDATION_RESTART_WAIT_SECONDS == 5.0
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    fetch, requested = _waiting_fetch(api, monkeypatch, {0: 2.0, 3: 3.0})
    assert revalidate_admission(admission, fetch=fetch) == admission
    assert len(requested) == 4 and capsys.readouterr().err == ""


def test_the_second_revalidation_decides_after_a_wait(api, monkeypatch):
    """A change that lands during the wait is seen by the second pass."""
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    fetch, requested = _waiting_fetch(api, monkeypatch, {3: 30.0})

    def changing(path):
        answer = fetch(path)
        if len(requested) == 4:
            api[RUN] = {**api[RUN], "status": "completed"}
        return answer

    with pytest.raises(AdmissionError, match="protected run changed"):
        revalidate_admission(admission, fetch=changing)
    assert len(requested) == 5


# --- a decision that waited for the rate-limit reset is read from the start ---

VERIFY_READS = 13
REVALIDATE_READS = 4
MAIN_REF = ROOT + "/git/ref/heads/main"


class _ResetOnce:
    """The real ``github_json`` over the fixture, with a scripted clock.

    The reads whose number is in ``limited`` answer with the primary rate
    limit: 403, ``X-RateLimit-Remaining: 0`` and a reset ``reset_in`` seconds
    away. ``during_wait`` runs inside the sleep: it is what happens on GitHub
    while the run waits. Each answered read is kept with the number of waits
    that came before it.
    """

    def __init__(
        self, api, monkeypatch, limited, *, reset_in=59 * 60, during_wait=None
    ):
        self.api, self.limited, self.reset_in = api, set(limited), reset_in
        self.during_wait = during_wait
        self.requests, self.answered, self.sleeps = [], [], []
        self.clock = 1_800_000_000.0
        module = admission_module
        monkeypatch.setattr(module.urllib.request, "build_opener", lambda *h: self)
        monkeypatch.setattr(module.time, "sleep", self.sleep)
        monkeypatch.setattr(module.time, "time", lambda: self.clock)
        monkeypatch.setattr(module, "_jitter_seconds", lambda: 0.0)
        monkeypatch.setattr(module._reset_waits, "waited", 0.0)
        monkeypatch.setattr(module._reset_waits, "started", 0)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.clock += seconds
        if self.during_wait is not None:
            self.during_wait()

    def open(self, request, timeout):
        import email.message
        import io
        import json
        import urllib.error

        index = len(self.requests)
        path = request.full_url.removeprefix("https://api.github.com")
        self.requests.append(path)
        if index in self.limited:
            headers = email.message.Message()
            headers["X-RateLimit-Limit"] = "60"
            headers["X-RateLimit-Remaining"] = "0"
            headers["X-RateLimit-Reset"] = str(int(self.clock) + self.reset_in)
            raise urllib.error.HTTPError(
                request.full_url,
                403,
                "rate limit exceeded",
                headers,
                io.BytesIO(b'{"message":"API rate limit exceeded"}'),
            )
        self.answered.append((len(self.sleeps), path))
        raw = json.dumps(self.api[path]).encode()

        class Answer(io.BytesIO):
            status = 200

        return Answer(raw)


def _clean_reads(decide, api):
    """The reads of one pass that never waits, in order."""
    reads = []

    def fetch(path):
        reads.append(path)
        return api[path]

    return decide(fetch), reads


def test_the_read_counts_of_the_two_decisions(api):
    admission, reads = _clean_reads(
        lambda f: verify_reviewed_pr(SELECTOR, fetch=f), api
    )
    assert len(reads) == VERIFY_READS
    _, reads = _clean_reads(lambda f: revalidate_admission(admission, fetch=f), api)
    assert len(reads) == REVALIDATE_READS


# --- A candidate file over 1 MB ------------------------------------------------
#
# GitHub's contents API answers such a file with ``encoding: none`` and an
# empty ``content``. Admission reads it by the blob id of its tree entry.

BIG = b"- name: made_up_case\n" * 60_000  # 1,260,000 bytes


def _blob_id(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def _serve_big(api: dict, raw: bytes = BIG, path: str = SELECTOR.companion) -> dict:
    """Answer ``path`` as GitHub answers a big file; return its blob answer."""
    sha = _blob_id(raw)
    for entry in api[f"{ROOT}/git/trees/{HEAD}?recursive=1"]["tree"]:
        if entry["path"] == path:
            entry.update(sha=sha, size=len(raw))
    api[f"{ROOT}/contents/{path}?ref={HEAD}"].update(
        sha=sha, size=len(raw), encoding="none", content=""
    )
    answer = {
        "sha": sha,
        "size": len(raw),
        "encoding": "base64",
        "content": base64.encodebytes(raw).decode(),
    }
    api[f"{ROOT}/git/blobs/{sha}"] = answer
    return answer


@pytest.mark.parametrize("path", [SELECTOR.companion, PATH], ids=["test", "module"])
def test_a_file_over_one_megabyte_is_admitted_by_its_blob_id(api, path):
    raw = BIG if path != PATH else PRIMARY + b"# made up\n" * 120_000
    assert 1_000_000 < len(raw) < 10 * 1024 * 1024
    _serve_big(api, raw, path)
    admission, reads = _clean_reads(
        lambda f: verify_reviewed_pr(SELECTOR, fetch=f), api
    )
    binding = admission["record"]["binding"]
    field = "rulespec_sha256" if path == PATH else "companion_sha256"
    assert binding[field] == hashlib.sha256(raw).hexdigest()
    # One read a file, as before: the budget of a signing run doesn't change.
    assert len(reads) == VERIFY_READS
    assert f"{ROOT}/git/blobs/{_blob_id(raw)}" in reads
    assert f"{ROOT}/contents/{path}?ref={HEAD}" not in reads


@pytest.mark.parametrize("size,by_blob_id", [(1_000_000, False), (1_000_001, True)])
def test_the_listed_size_chooses_the_read(api, size, by_blob_id):
    raw = b"#" * size
    _serve_big(api, raw)
    contents = f"{ROOT}/contents/{SELECTOR.companion}?ref={HEAD}"
    api[contents].update(encoding="base64", content=base64.b64encode(raw).decode())
    _, reads = _clean_reads(lambda f: verify_reviewed_pr(SELECTOR, fetch=f), api)
    assert (contents in reads) is not by_blob_id
    assert (f"{ROOT}/git/blobs/{_blob_id(raw)}" in reads) is by_blob_id


OTHER = BIG[:-2] + b"X\n"  # as long as BIG
LONGER = BIG + b"#"
BAD_BLOB_ANSWERS = {
    "another blob id": ({"sha": "f" * 40}, "not a regular file"),
    "no blob id": ({"sha": None}, "not a regular file"),
    "no text": ({"encoding": "none", "content": ""}, "not a regular file"),
    "plain text": (
        {"encoding": "utf-8", "content": BIG.decode()},
        "not a regular file",
    ),
    "no content": ({"content": ...}, "encoding is invalid"),
    "broken base64": ({"content": "!!!!"}, "encoding is invalid"),
    "another stated size": ({"size": len(BIG) + 1}, "size differs"),
    "other bytes, another length": (
        {"content": base64.b64encode(LONGER).decode(), "size": len(LONGER)},
        "size differs",
    ),
    "other bytes, same length": (
        {"content": base64.b64encode(OTHER).decode()},
        "does not hash to its Git blob id",
    ),
}


@pytest.mark.parametrize("case", BAD_BLOB_ANSWERS)
def test_a_wrong_blob_answer_is_refused(api, case):
    change, message = BAD_BLOB_ANSWERS[case]
    answer = _serve_big(api)
    for field, value in change.items():
        if value is ...:
            del answer[field]
        else:
            answer[field] = value
    with pytest.raises(AdmissionError, match=message):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


@pytest.mark.parametrize("extra", [0, 1])
def test_a_file_over_ten_mebibytes_is_refused_before_its_read(api, extra):
    _serve_big(api, b"#" * (10 * 1024 * 1024 + extra))
    reads = []

    def fetch(path):
        reads.append(path)
        return api[path]

    if not extra:
        verify_reviewed_pr(SELECTOR, fetch=fetch)
        return
    with pytest.raises(AdmissionError, match="exceeds its size bound"):
        verify_reviewed_pr(SELECTOR, fetch=fetch)
    assert not any("/git/blobs/" in path for path in reads)
    assert not any(SELECTOR.companion in path for path in reads)


@pytest.mark.parametrize("mode", ["100755", "120000"])
def test_a_big_file_with_another_mode_is_refused(api, mode):
    _serve_big(api)
    for entry in api[f"{ROOT}/git/trees/{HEAD}?recursive=1"]["tree"]:
        if entry["path"] == SELECTOR.companion:
            entry["mode"] = mode
    with pytest.raises(AdmissionError, match="regular blob"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_an_empty_contents_answer_is_still_refused(api):
    """No size in the tree: the contents read stays, and its answer refuses."""
    _serve_big(api)
    for entry in api[f"{ROOT}/git/trees/{HEAD}?recursive=1"]["tree"]:
        entry.pop("size", None)
    with pytest.raises(AdmissionError, match="not a regular file"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)


def test_a_limited_blob_read_waits_like_every_other_read(api, monkeypatch):
    _serve_big(api)
    expected, clean = _clean_reads(lambda f: verify_reviewed_pr(SELECTOR, fetch=f), api)
    limited = next(i for i, path in enumerate(clean) if "/git/blobs/" in path)
    world = _ResetOnce(api, monkeypatch, {limited})
    assert verify_reviewed_pr(SELECTOR, may_wait_for_reset=True) == expected
    assert world.requests == clean[: limited + 1] + clean


@pytest.mark.parametrize("limited", range(VERIFY_READS))
def test_an_admission_that_waited_for_the_reset_is_read_from_the_start(
    api, monkeypatch, capsys, limited
):
    expected, clean = _clean_reads(lambda f: verify_reviewed_pr(SELECTOR, fetch=f), api)
    world = _ResetOnce(api, monkeypatch, {limited})
    assert verify_reviewed_pr(SELECTOR, may_wait_for_reset=True) == expected
    assert world.sleeps == [59 * 60 + 10.0]
    # Before the wait: the reads up to the refused one. After the wait: every
    # read of the admission, from the first one. The refused read was not
    # repeated in place.
    assert world.requests == clean[: limited + 1] + clean
    assert [path for waits, path in world.answered if waits == 1] == clean
    assert [path for waits, path in world.answered if waits == 0] == clean[:limited]
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2 and "waiting 3550s for the stated reset" in err[0]
    assert err[1] == (
        "GitHub admission decision: a read waited for the rate-limit reset; "
        "reading all of it again"
    )


@pytest.mark.parametrize("limited", range(VERIFY_READS))
def test_a_main_that_moved_during_the_wait_refuses_the_admission(
    api, monkeypatch, limited
):
    """No admission mixes reads from before and after the wait.

    Main moves while the run waits. One pass reads the main ref once (its
    third read), so a pass that kept that read and went on after a later
    wait would admit on the old main. The pass is dropped instead.
    """

    def main_moves():
        api[MAIN_REF] = {"object": {"sha": "9" * 40}}

    world = _ResetOnce(api, monkeypatch, {limited}, during_wait=main_moves)
    with pytest.raises(AdmissionError, match="PR base is not the current main head"):
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True)
    assert len(world.sleeps) == 1
    # The refusal comes from the third read of the pass after the wait.
    assert [path for waits, path in world.answered if waits == 1][-1] == MAIN_REF
    assert len([1 for waits, _ in world.answered if waits == 1]) == 3


def test_one_pass_alone_does_not_see_a_main_that_moves_after_its_read(api):
    """The control of the test above: why the pass must not go on after a wait."""
    reads = []

    def fetch(path):
        answer = api[path]
        reads.append(path)
        if len(reads) == 3:
            assert path == MAIN_REF
            api[MAIN_REF] = {"object": {"sha": "9" * 40}}
        return answer

    assert verify_reviewed_pr(SELECTOR, fetch=fetch)["record"]["base_sha"] == BASE
    assert reads.count(MAIN_REF) == 1


@pytest.mark.parametrize("limited", range(VERIFY_READS))
def test_a_harmless_change_during_the_wait_is_decided_on_the_later_state_only(
    api, monkeypatch, limited
):
    """A comment review lands during the wait. A pass that kept its earlier
    review read would refuse ("reviews changed during admission"); the new
    pass reads the later state only and admits it."""
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)

    def a_comment_lands():
        api[REVIEWS] = api[REVIEWS] + [
            {
                "id": 99,
                "state": "COMMENTED",
                "commit_id": HEAD,
                "user": {"id": 5, "login": "someone", "type": "User"},
            }
        ]

    _ResetOnce(api, monkeypatch, {limited}, during_wait=a_comment_lands)
    assert verify_reviewed_pr(SELECTOR, may_wait_for_reset=True) == expected


@pytest.mark.parametrize("limited", range(VERIFY_READS))
def test_a_veto_that_lands_during_the_wait_refuses_the_admission(
    api, monkeypatch, limited
):
    def a_veto_lands():
        api[REVIEWS] = api[REVIEWS] + [
            {
                "id": 99,
                "state": "CHANGES_REQUESTED",
                "commit_id": HEAD,
                "user": {"id": 5, "login": "someone", "type": "User"},
            }
        ]

    _ResetOnce(api, monkeypatch, {limited}, during_wait=a_veto_lands)
    with pytest.raises(AdmissionError, match="unresolved changes requested"):
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True)


@pytest.mark.parametrize("limited", range(REVALIDATE_READS))
def test_a_revalidation_never_waits_for_the_reset(api, monkeypatch, capsys, limited):
    """A revalidation runs in or after the signing steps: a used-up hourly
    budget fails it at once. Only the preflight admission waits."""
    import urllib.error

    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _ResetOnce(api, monkeypatch, {limited})
    with pytest.raises(urllib.error.HTTPError) as caught:
        revalidate_admission(admission)
    assert caught.value.code == 403
    assert world.sleeps == [] and len(world.requests) == limited + 1
    assert admission_module._reset_waits.started == 0
    assert admission_module._reset_waits.thread is None
    assert "beyond the bound of one read, not retried" in capsys.readouterr().err


@pytest.mark.parametrize("limited", range(VERIFY_READS))
def test_an_admission_without_the_preflight_switch_never_waits_for_the_reset(
    api, monkeypatch, limited
):
    """The root provisioner admits with the default: no wait for the reset."""
    import urllib.error

    world = _ResetOnce(api, monkeypatch, {limited})
    with pytest.raises(urllib.error.HTTPError):
        verify_reviewed_pr(SELECTOR)
    assert world.sleeps == [] and len(world.requests) == limited + 1
    assert admission_module._reset_waits.started == 0


@pytest.mark.parametrize("value", [1, "true", "yes", None, 0])
def test_only_the_exact_true_switch_lets_an_admission_wait(api, monkeypatch, value):
    import urllib.error

    world = _ResetOnce(api, monkeypatch, {3})
    with pytest.raises(urllib.error.HTTPError):
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=value)
    assert world.sleeps == []


CHANGES_DURING_A_WAIT = {
    "the run ended": (
        lambda api: api.__setitem__(RUN, {**api[RUN], "status": "completed"}),
        "protected run changed",
    ),
    "the head moved": (
        lambda api: api.__setitem__(
            PR, {**api[PR], "head": {**api[PR]["head"], "sha": "9" * 40}}
        ),
        "candidate PR identity, head, or main base differs",
    ),
    "the pull request closed": (
        lambda api: api.__setitem__(PR, {**api[PR], "state": "closed"}),
        "candidate PR identity, head, or main base differs",
    ),
    "main moved": (
        lambda api: api.__setitem__(MAIN_REF, {"object": {"sha": "9" * 40}}),
        "live approval or candidate differs",
    ),
    "a veto landed": (
        lambda api: api.__setitem__(
            REVIEWS,
            api[REVIEWS]
            + [
                {
                    "id": 99,
                    "state": "CHANGES_REQUESTED",
                    "commit_id": HEAD,
                    "user": {"id": 5, "login": "someone", "type": "User"},
                }
            ],
        ),
        "unresolved changes requested",
    ),
}


@pytest.mark.parametrize("limited", range(REVALIDATE_READS))
@pytest.mark.parametrize(
    "change", CHANGES_DURING_A_WAIT, ids=list(CHANGES_DURING_A_WAIT)
)
def test_a_change_during_a_retry_sleep_refuses_the_revalidation(
    api, monkeypatch, change, limited
):
    """Whichever read slept in a short retry, and also when the changed
    object was read before the sleep: the revalidation decides on the state
    after it."""
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    mutate, refusal = CHANGES_DURING_A_WAIT[change]
    world = _LimitedOnce(api, monkeypatch, {limited})
    world.during_sleep = lambda: mutate(api)
    with pytest.raises(AdmissionError, match=refusal):
        revalidate_admission(admission)
    assert world.sleeps == [30.0]


def test_a_second_refusal_after_the_wait_fails_the_admission(api, monkeypatch, capsys):
    import urllib.error

    # Read 5 waits for the reset; the first read after the wait is refused too.
    world = _ResetOnce(api, monkeypatch, {5, 6})
    with pytest.raises(urllib.error.HTTPError) as caught:
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True)
    assert caught.value.code == 403
    assert world.sleeps == [3550.0] and len(world.requests) == 7
    assert "already waited for once in this process" in capsys.readouterr().err
    assert admission_module._reset_waits.thread is None


def test_a_reset_beyond_the_cap_fails_the_admission_without_a_wait(api, monkeypatch):
    import urllib.error

    world = _ResetOnce(api, monkeypatch, {4}, reset_in=2 * 3600)
    with pytest.raises(urllib.error.HTTPError):
        verify_reviewed_pr(SELECTOR)
    assert world.sleeps == [] and len(world.requests) == 5


def test_two_revalidations_of_one_process_never_wait_for_the_reset(api, monkeypatch):
    """The promotion revalidates twice in one process, while the apply signer
    holds the signing key: neither revalidation waits for the reset."""
    import urllib.error

    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    # First revalidation: reads 0-3. Second: read 4 is answered, 5 is refused.
    world = _ResetOnce(api, monkeypatch, {5})
    assert revalidate_admission(admission) == admission
    with pytest.raises(urllib.error.HTTPError):
        revalidate_admission(admission)
    assert world.sleeps == [] and len(world.requests) == 6


def test_a_fetch_of_the_caller_never_waits_for_the_reset(api, monkeypatch):
    """Only ``github_json`` waits. A limit answer of another fetch is raised."""
    import email.message
    import io
    import urllib.error

    world = _ResetOnce(api, monkeypatch, set())
    headers = email.message.Message()
    headers["X-RateLimit-Remaining"] = "0"
    headers["X-RateLimit-Reset"] = str(int(world.clock) + 59 * 60)
    refused = urllib.error.HTTPError(
        "https://api.github.com" + PR,
        403,
        "rate limit exceeded",
        headers,
        io.BytesIO(b"{}"),
    )
    reads = []

    def fetch(path):
        reads.append(path)
        if len(reads) == 5:
            raise refused
        return api[path]

    with pytest.raises(urllib.error.HTTPError) as caught:
        verify_reviewed_pr(SELECTOR, fetch=fetch)
    assert caught.value is refused
    assert world.sleeps == [] and len(reads) == 5
    assert admission_module._reset_waits.started == 0


@pytest.mark.parametrize("limited", range(VERIFY_READS))
def test_a_short_retry_restarts_an_admission(api, monkeypatch, capsys, limited):
    """No admission holds a read from before a sleep: a pass in which a read
    slept in a short retry is dropped and all reads are taken again."""
    expected, clean = _clean_reads(lambda f: verify_reviewed_pr(SELECTOR, fetch=f), api)
    world = _LimitedOnce(api, monkeypatch, {limited})
    monkeypatch.setattr(admission_module._reset_waits, "started", 0)
    assert verify_reviewed_pr(SELECTOR) == expected
    assert world.sleeps == [30.0]
    # Pass 1: every read, one of them twice. Pass 2: every read once.
    assert len(world.requests) == 2 * VERIFY_READS + 1
    paths = [url.removeprefix("https://api.github.com") for url in world.requests]
    assert paths[VERIFY_READS + 1 :] == clean
    assert capsys.readouterr().err.splitlines()[-1] == (
        "GitHub admission decision: reads waited 30s; reading all of it again"
    )


@pytest.mark.parametrize("limited", range(3, VERIFY_READS))
def test_a_main_that_moved_during_a_retry_sleep_refuses_the_admission(
    api, monkeypatch, limited
):
    """Review finding: the main ref is the third read of an admission. A
    later read sleeps in a short retry and main moves during the sleep. An
    admission that went on with its earlier reads would complete on the old
    main; the pass is dropped and the new pass refuses."""

    def main_moves():
        api[MAIN_REF] = {"object": {"sha": "9" * 40}}

    world = _LimitedOnce(api, monkeypatch, {limited})
    world.during_sleep = main_moves
    with pytest.raises(AdmissionError, match="PR base is not the current main head"):
        verify_reviewed_pr(SELECTOR)
    assert world.sleeps == [30.0]
    assert len(world.requests) == VERIFY_READS + 1 + 3


def test_even_a_one_second_retry_restarts_an_admission(api, monkeypatch):
    world = _LimitedOnce(api, monkeypatch, {4}, retry_after="1")
    verify_reviewed_pr(SELECTOR)
    assert world.sleeps == [1.0] and len(world.requests) == 2 * VERIFY_READS + 1


def test_retry_sleeps_in_both_passes_refuse_the_admission(api, monkeypatch):
    world = _LimitedOnce(api, monkeypatch, {2, VERIFY_READS + 5})
    with pytest.raises(AdmissionError, match="could not be taken at one moment"):
        verify_reviewed_pr(SELECTOR)
    assert world.sleeps == [30.0, 30.0]
    assert len(world.requests) == 2 * VERIFY_READS + 2


class _BudgetWorld:
    """The real ``github_json`` over the fixture; each answer has budget headers.

    Reads whose index is in ``limited`` answer with the primary rate limit
    (reset ``reset_in`` seconds away) instead.
    """

    def __init__(self, api, monkeypatch, headers_for, limited=(), reset_in=3000):
        self.api, self.headers_for, self.requests = api, headers_for, []
        self.limited, self.reset_in, self.sleeps = set(limited), reset_in, []
        self.clock = 1_765_000_000.0
        module = admission_module
        monkeypatch.setattr(module.urllib.request, "build_opener", lambda *h: self)
        monkeypatch.setattr(module._read_budget, "value", None, raising=False)
        monkeypatch.setattr(module.time, "sleep", self.sleep)
        monkeypatch.setattr(module.time, "time", lambda: self.clock)
        monkeypatch.setattr(module, "_jitter_seconds", lambda: 0.0)
        monkeypatch.setattr(module._reset_waits, "waited", 0.0)
        monkeypatch.setattr(module._reset_waits, "started", 0)
        monkeypatch.setattr(module._reset_waits, "thread", None)

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.clock += seconds

    def open(self, request, timeout):
        import email.message
        import io
        import json
        import urllib.error

        assert request.get_header("Authorization") is None
        index = len(self.requests)
        self.requests.append(request.full_url)
        if index in self.limited:
            headers = email.message.Message()
            headers["X-RateLimit-Remaining"] = "0"
            headers["X-RateLimit-Reset"] = str(int(self.clock) + self.reset_in)
            raise urllib.error.HTTPError(
                request.full_url,
                403,
                "rate limit exceeded",
                headers,
                io.BytesIO(b'{"message": "API rate limit exceeded"}'),
            )
        path = request.full_url.removeprefix("https://api.github.com")
        headers = email.message.Message()
        for name, value in self.headers_for(index).items():
            headers[name] = value

        class Answer(io.BytesIO):
            status = 200

        answer = Answer(json.dumps(self.api[path]).encode())
        answer.headers = headers
        return answer


def _budget_lines(err: str) -> list[str]:
    return [line for line in err.splitlines() if "admission budget" in line]


def _countdown(i):
    return {"X-RateLimit-Remaining": str(59 - i), "X-RateLimit-Reset": "1765"}


def test_an_admission_logs_the_budget_of_its_first_and_last_read(
    api, monkeypatch, capsys
):
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _BudgetWorld(api, monkeypatch, _countdown)
    assert verify_reviewed_pr(SELECTOR) == expected
    assert len(world.requests) == 13
    assert _budget_lines(capsys.readouterr().err) == [
        "GitHub admission budget at the first read of the admission: "
        "x-ratelimit-remaining=59 x-ratelimit-reset=1765",
        "GitHub admission budget at the last read of the admission: "
        "x-ratelimit-remaining=47 x-ratelimit-reset=1765",
    ]


def test_the_last_line_has_the_budget_of_the_last_page_of_reviews(
    api, monkeypatch, capsys
):
    comments = [
        {"id": 100 + n, "state": "COMMENTED", "user": {"id": 7, "login": "x"}}
        for n in range(100)
    ]
    api[REVIEWS] = comments
    api[PR + "/reviews?per_page=100&page=2"] = [
        {
            "id": 1,
            "state": "APPROVED",
            "commit_id": HEAD,
            "user": {"id": 6076111, "login": "MaxGhenis", "type": "User"},
        }
    ]
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _BudgetWorld(api, monkeypatch, _countdown)
    assert verify_reviewed_pr(SELECTOR) == expected
    # Two reviews reads of two pages each: 15 reads; the last is page 2.
    assert len(world.requests) == 15
    assert world.requests[-1].endswith("/reviews?per_page=100&page=2")
    lines = _budget_lines(capsys.readouterr().err)
    assert len(lines) == 2 and lines[1].endswith(
        "last read of the admission: x-ratelimit-remaining=45 x-ratelimit-reset=1765"
    )


def test_an_admission_that_starts_over_logs_its_first_read_again(
    api, monkeypatch, capsys
):
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _BudgetWorld(api, monkeypatch, _countdown, limited={3})
    assert verify_reviewed_pr(SELECTOR, may_wait_for_reset=True) == expected
    assert world.sleeps == [3010.0] and len(world.requests) == 17
    lines = _budget_lines(capsys.readouterr().err)
    assert [line.split(": ")[0] for line in lines] == [
        "GitHub admission budget at the first read of the admission",
        "GitHub admission budget at the first read of the admission",
        "GitHub admission budget at the last read of the admission",
    ]
    assert "remaining=59 " in lines[0] and "remaining=55 " in lines[1]
    assert "remaining=43 " in lines[2]


# --- the preflight waits before the rest of its job runs out of requests -----


def _budget_left(start, *, reset_in=1800):
    """Headers of read ``i``: ``start - i`` requests left, one fixed reset."""

    def headers_for(index):
        return {
            "X-RateLimit-Remaining": str(max(0, start - index)),
            "X-RateLimit-Reset": str(1_765_000_000 + reset_in),
        }

    return headers_for


def test_the_reads_after_the_preflight_are_23_plus_2k_and_one_for_records():
    """The provisioner's admission and three revalidations; one more read
    when the run reads its review records."""
    after = admission_module.reads_after_preflight
    for units in range(1, admission_module.MAX_PROMOTION_UNITS + 1):
        assert after(units, review_records=False) == (11 + 2 * units) + 3 * 4
        assert after(units, review_records=False) == 23 + 2 * units
        assert after(units, review_records=True) == 24 + 2 * units
        # With the preflight admission: the reads of one whole run.
        assert (11 + 2 * units) + after(units, review_records=False) == 34 + 4 * units
        assert (11 + 2 * units) + after(units, review_records=True) == 35 + 4 * units
    assert 35 + 4 * admission_module.MAX_PROMOTION_UNITS == 59
    assert 59 <= admission_module.ANONYMOUS_REQUESTS_PER_HOUR
    assert 35 + 4 * (admission_module.MAX_PROMOTION_UNITS + 1) > 60
    for bad in (0, -1, True, "1", 1.0, None):
        with pytest.raises(AdmissionError, match="unit count"):
            after(bad, review_records=True)
    for bad in (None, 1, 0, "true", "yes"):
        with pytest.raises(AdmissionError, match="review-record mode"):
            after(1, review_records=bad)
    with pytest.raises(TypeError):
        after(1)


@pytest.mark.parametrize(
    "records, left, waits",
    [
        # No review records: the rest of a one-unit job takes 25 reads.
        (False, 25, False),
        (False, 24, True),
        # With review records it takes 26.
        (True, 26, False),
        (True, 25, True),
    ],
)
def test_the_reserve_is_exact_for_the_mode_of_the_run(
    api, monkeypatch, records, left, waits
):
    """Review nit: the reserve counted the review-record read also for a run
    that reads no review records, so 25 left at one unit waited an hour for
    nothing."""
    reserve = admission_module.reads_after_preflight(1, review_records=records)
    # Read i leaves ``left + 12 - i``: the last read (i = 12) leaves ``left``.
    world = _BudgetWorld(api, monkeypatch, _budget_left(left + 12))
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=reserve)
    assert world.sleeps == ([1810.0] if waits else [])


def _budget_at(world, left, *, reset_in=1800, date_offset=None):
    """Every answer: ``left`` requests, a reset ``reset_in`` after the clock
    of the world at that read, and (optionally) a ``Date`` that differs from
    that clock by ``date_offset`` seconds."""
    import email.utils

    def headers_for(index):
        headers = {
            "X-RateLimit-Remaining": str(left),
            "X-RateLimit-Reset": str(int(world.clock) + reset_in),
        }
        if date_offset is not None:
            headers["Date"] = email.utils.formatdate(
                world.clock + date_offset, usegmt=True
            )
        return headers

    world.headers_for = headers_for
    return world


def test_after_a_reset_wait_a_low_budget_gets_no_second_wait(api, monkeypatch):
    """The preflight waited for a used-up budget. The pass after the wait
    passes, its last read leaves too little, and the reset it states is
    near and waitable: the one wait of the process is used, so no second
    wait starts and the pass is the admission."""
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _budget_at(_BudgetWorld(api, monkeypatch, None, limited={3}), 3)
    assert (
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
        == expected
    )
    assert world.sleeps == [3010.0]
    assert len(world.requests) == 4 + VERIFY_READS
    assert admission_module._reset_waits.started == 1


def test_after_a_reserve_wait_a_budget_that_is_still_low_is_used(api, monkeypatch):
    """The reserve wait was taken; the pass after it leaves too little again
    (other users of the address), with a new reset that could be waited for.
    No second wait: the later pass is the admission."""
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _budget_at(_BudgetWorld(api, monkeypatch, None), 3)
    assert (
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
        == expected
    )
    assert world.sleeps == [1810.0]
    assert len(world.requests) == 2 * VERIFY_READS
    assert admission_module._reset_waits.started == 1


@pytest.mark.parametrize("date_offset", [-300, -60, 0, 60, 300])
def test_the_reserve_wait_is_taken_when_the_answer_date_fits_the_clock(
    api, monkeypatch, date_offset
):
    world = _budget_at(_BudgetWorld(api, monkeypatch, None), 3, date_offset=date_offset)
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert world.sleeps == [1810.0]


@pytest.mark.parametrize("date_offset", [-7200, -1800, -301, 301, 1800, 7200])
def test_the_reserve_wait_is_not_taken_when_the_answer_date_does_not_fit(
    api, monkeypatch, date_offset
):
    """Review nit: the same clock rule as for a refused read. The reset is a
    time of the server's clock; when that clock disagrees with the runner
    clock by more than 300 seconds, no wait is computed."""
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _budget_at(_BudgetWorld(api, monkeypatch, None), 3, date_offset=date_offset)
    assert (
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
        == expected
    )
    assert world.sleeps == [] and len(world.requests) == VERIFY_READS
    assert admission_module._reset_waits.started == 0


@pytest.mark.parametrize("date", ["not a date", "Wed, 21 Oct 2037 07:28:00", ""])
def test_a_reserve_answer_without_a_usable_date_is_measured_by_the_local_clock(
    api, monkeypatch, date
):
    world = _BudgetWorld(api, monkeypatch, None)
    world.headers_for = lambda index: {
        "X-RateLimit-Remaining": "3",
        "X-RateLimit-Reset": str(int(world.clock) + 1800),
        "Date": date,
    }
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert world.sleeps == [1810.0]


def test_a_preflight_with_too_little_budget_left_waits_and_reads_again(
    api, monkeypatch, capsys
):
    """25 requests are left after the admission and the rest of the job needs
    26: the preflight waits for the reset, then takes its admission again."""
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    # Read i leaves 37 - i: the last read (i = 12) leaves 25.
    world = _BudgetWorld(api, monkeypatch, _budget_left(37))
    reserve = admission_module.reads_after_preflight(1, review_records=True)
    assert reserve == 26
    assert (
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=reserve)
        == expected
    )
    assert world.sleeps == [1810.0]
    assert len(world.requests) == 2 * VERIFY_READS
    assert world.requests[:VERIFY_READS] == world.requests[VERIFY_READS:]
    assert admission_module._reset_waits.started == 1
    assert (
        "GitHub admission decision: fewer than 26 requests are left for the "
        "rest of the job; waiting 1810s for the stated reset, then reading "
        "all of it again"
    ) in capsys.readouterr().err


def test_a_preflight_with_enough_budget_left_does_not_wait(api, monkeypatch):
    # The last read leaves exactly 26: enough.
    world = _BudgetWorld(api, monkeypatch, _budget_left(38))
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert world.sleeps == [] and len(world.requests) == VERIFY_READS
    assert admission_module._reset_waits.started == 0


def test_the_reserve_wait_decides_on_the_state_after_the_wait(api, monkeypatch):
    """The first pass admitted; main moves during the reserve wait. The
    admission is the later pass only, and it refuses."""
    world = _BudgetWorld(api, monkeypatch, _budget_left(37))
    plain_sleep = world.sleep

    def sleep(seconds):
        plain_sleep(seconds)
        api[MAIN_REF] = {"object": {"sha": "9" * 40}}

    monkeypatch.setattr(admission_module.time, "sleep", sleep)
    with pytest.raises(AdmissionError, match="PR base is not the current main head"):
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert world.sleeps == [1810.0] and len(world.requests) == VERIFY_READS + 3


def test_without_the_preflight_switch_a_low_budget_is_never_waited_for(
    api, monkeypatch
):
    """The root provisioner: no wait, whatever is left and whatever it asks."""
    world = _BudgetWorld(api, monkeypatch, _budget_left(13))
    verify_reviewed_pr(SELECTOR, reserve_reads=26)
    verify_reviewed_pr(SELECTOR)
    assert world.sleeps == [] and admission_module._reset_waits.started == 0


def test_the_reserve_wait_is_the_one_wait_of_the_process(api, monkeypatch):
    """After the reserve wait the budget is low again (other users of the
    address): no second wait; the admission of the later pass is returned."""
    world = _BudgetWorld(api, monkeypatch, _budget_left(37))
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert len(world.sleeps) == 1 and len(world.requests) == 2 * VERIFY_READS
    # And a used-up budget later in the process fails at once.
    import urllib.error

    world.limited = {len(world.requests) + 2}
    with pytest.raises(urllib.error.HTTPError):
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert len(world.sleeps) == 1


def test_a_reset_wait_for_a_used_up_budget_leaves_no_reserve_wait(api, monkeypatch):
    world = _BudgetWorld(api, monkeypatch, _budget_left(20), limited={3})
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert world.sleeps == [3010.0]
    assert len(world.requests) == 4 + VERIFY_READS


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-RateLimit-Remaining": "3"},
        {"X-RateLimit-Reset": str(1_765_000_000 + 1800)},
        {"X-RateLimit-Remaining": "x", "X-RateLimit-Reset": "1765001800"},
        {"X-RateLimit-Remaining": "-1", "X-RateLimit-Reset": "1765001800"},
        {"X-RateLimit-Remaining": "3", "X-RateLimit-Reset": "soon"},
        {"X-RateLimit-Remaining": "٣", "X-RateLimit-Reset": "1765001800"},
        # The window already ended, by the runner clock.
        {"X-RateLimit-Remaining": "3", "X-RateLimit-Reset": "1764999000"},
        {"X-RateLimit-Remaining": "3", "X-RateLimit-Reset": "0"},
        # Beyond the bound of one wait (3900 s with the margin).
        {"X-RateLimit-Remaining": "3", "X-RateLimit-Reset": str(1_765_000_000 + 3891)},
        {"X-RateLimit-Remaining": "3", "X-RateLimit-Reset": "999999999999"},
    ],
    ids=[
        "no headers",
        "no reset",
        "no remaining",
        "remaining not digits",
        "remaining negative",
        "reset not digits",
        "remaining non-ASCII digit",
        "reset in the past",
        "reset zero",
        "reset beyond the bound",
        "reset absurd",
    ],
)
def test_a_budget_that_is_not_plainly_stated_is_never_waited_for(
    api, monkeypatch, headers
):
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    world = _BudgetWorld(api, monkeypatch, lambda index: headers)
    assert (
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
        == expected
    )
    assert world.sleeps == [] and len(world.requests) == VERIFY_READS
    assert admission_module._reset_waits.started == 0


def test_the_reserve_wait_at_the_bound_is_taken(api, monkeypatch):
    world = _BudgetWorld(
        api,
        monkeypatch,
        lambda index: {
            "X-RateLimit-Remaining": "3",
            "X-RateLimit-Reset": str(1_765_000_000 + 3890),
        },
    )
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
    assert world.sleeps == [3900.0]


@pytest.mark.parametrize("reserve", [0, -5, True, "26", 26.0, None])
def test_a_reserve_that_is_not_a_positive_integer_reserves_nothing(
    api, monkeypatch, reserve
):
    world = _BudgetWorld(api, monkeypatch, _budget_left(13))
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=reserve)
    assert world.sleeps == []


def test_a_fetch_of_the_caller_gives_no_budget_to_reserve_on(api, monkeypatch):
    """The budget of an earlier ``github_json`` read is not carried into a
    decision that reads through another fetch."""
    world = _BudgetWorld(api, monkeypatch, _budget_left(13))
    verify_reviewed_pr(SELECTOR)
    assert admission_module._read_budget.last == (1, 1_765_001_800, None)
    verify_reviewed_pr(
        SELECTOR, fetch=api.__getitem__, may_wait_for_reset=True, reserve_reads=26
    )
    assert world.sleeps == []


def test_a_retry_sleep_and_a_reserve_wait_fit_the_three_passes(api, monkeypatch):
    """Pass 1 slept in a short retry, pass 2 was clean but left too little,
    pass 3 is the admission."""
    world = _BudgetWorld(api, monkeypatch, _budget_left(50))
    calls = {"n": 0}
    plain_open = world.open

    def open_with_one_retry(request, timeout):
        calls["n"] += 1
        if calls["n"] == 5:
            import email.message
            import io
            import urllib.error

            headers = email.message.Message()
            headers["Retry-After"] = "2"
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", headers, io.BytesIO(b"{}")
            )
        return plain_open(request, timeout)

    world.open = open_with_one_retry
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    assert (
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=26)
        == expected
    )
    # Reads 0-12 of pass 1, 13-25 of pass 2 (leaves 50 - 25 = 25 < 26), then
    # the reserve wait and pass 3.
    assert world.sleeps == [2.0, 1808.0]
    assert len(world.requests) == 3 * VERIFY_READS


def test_a_revalidation_logs_the_budget_of_its_first_and_last_read(
    api, monkeypatch, capsys
):
    admission = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    _BudgetWorld(api, monkeypatch, _countdown)
    assert revalidate_admission(admission) == admission
    assert _budget_lines(capsys.readouterr().err) == [
        "GitHub admission budget at the first read of the revalidation: "
        "x-ratelimit-remaining=59 x-ratelimit-reset=1765",
        "GitHub admission budget at the last read of the revalidation: "
        "x-ratelimit-remaining=56 x-ratelimit-reset=1765",
    ]


@pytest.mark.parametrize("remaining", ["0", "60", "-1", "x"])
def test_the_budget_headers_do_not_change_the_admission(api, monkeypatch, remaining):
    expected = verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    _BudgetWorld(
        api,
        monkeypatch,
        lambda i: {"X-RateLimit-Remaining": remaining, "X-RateLimit-Reset": "1"},
    )
    assert verify_reviewed_pr(SELECTOR) == expected
    assert revalidate_admission(expected) == expected


def test_a_refused_admission_still_logs_its_first_read(api, monkeypatch, capsys):
    api[PR]["state"] = "closed"
    _BudgetWorld(
        api,
        monkeypatch,
        lambda i: {"X-RateLimit-Remaining": "12", "X-RateLimit-Reset": "99"},
    )
    with pytest.raises(AdmissionError, match="identity"):
        verify_reviewed_pr(SELECTOR)
    lines = _budget_lines(capsys.readouterr().err)
    assert len(lines) == 1 and "first read" in lines[0] and "remaining=12" in lines[0]


def test_budget_header_text_is_bounded_and_printable(api, monkeypatch, capsys):
    hostile = "1 \x1b[31m::error::x" + "9" * 100
    _BudgetWorld(
        api,
        monkeypatch,
        lambda i: {"X-RateLimit-Remaining": hostile, "X-RateLimit-Reset": "2"},
    )
    verify_reviewed_pr(SELECTOR)
    lines = _budget_lines(capsys.readouterr().err)
    assert len(lines) == 2
    for line in lines:
        assert line.startswith("GitHub admission budget at the ")
        value = line.split("x-ratelimit-remaining=", 1)[1].split(" ", 1)[0]
        assert len(value) == 64 and "\x1b" not in value and " " not in value


def test_no_budget_line_without_headers_or_through_an_injected_fetch(
    api, monkeypatch, capsys
):
    verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    _BudgetWorld(api, monkeypatch, lambda i: {})
    verify_reviewed_pr(SELECTOR)
    assert _budget_lines(capsys.readouterr().err) == []


def test_the_budget_of_a_read_on_another_thread_is_not_logged(api, monkeypatch, capsys):
    import threading

    world = _BudgetWorld(api, monkeypatch, _countdown)

    def fetch(path):
        # Each read of this admission also starts a real read on another
        # thread; its budget must not appear under this admission's label.
        worker = threading.Thread(target=admission_module.github_json, args=(RUN,))
        worker.start()
        worker.join()
        return api[path]

    verify_reviewed_pr(SELECTOR, fetch=fetch)
    assert len(world.requests) == 13
    assert _budget_lines(capsys.readouterr().err) == []


# --- Which reads send a credential (docs/reviewed-pr-promotion.md) ----------
#
# Only the preflight and the review-record reader may pass the job's read-only
# token; the root provisioner, the revalidations and the publication recheck
# read through the default reader and send no ``Authorization`` header, also
# when the step variable is set in the process environment.

TOKEN = "ghs_" + "T" * 36
# Synthetic, in the shape of GitHub's stateless installation token
# (``ghs_APPID_JWT``, about 520 characters, two dots); not a token.
STATELESS_TOKEN = "ghs_1234567_" + ".".join(["h" * 36, "p-_" * 100, "s-_" * 57])


class _HeaderWorld:
    """The real ``github_json`` over a fake connection that keeps each header.

    ``token_headers`` are the headers of every answer to a read with the
    token; ``anonymous`` holds, in order, the headers (or the error) of each
    anonymous read of the run object; other anonymous reads have none.
    """

    def __init__(self, api, monkeypatch, *, token_headers=None, anonymous=()):
        self.api = api
        self.requests: list[tuple[str, str | None]] = []
        self.token_headers = token_headers
        self.anonymous = list(anonymous)
        self.sleeps: list[float] = []
        monkeypatch.setattr(admission_module.time, "sleep", self.sleeps.append)
        monkeypatch.setattr(admission_module, "_jitter_seconds", lambda: 0.0)
        monkeypatch.setattr(
            admission_module.urllib.request, "build_opener", lambda *handlers: self
        )
        monkeypatch.setattr(admission_module._reset_waits, "started", 0)
        monkeypatch.setattr(admission_module._reset_waits, "thread", None)
        monkeypatch.setattr(admission_module._reset_waits, "waited", 0.0)
        monkeypatch.setattr(admission_module._reset_waits, "run_rereads", 0)

    def open(self, request, timeout):
        path = request.full_url.removeprefix("https://api.github.com")
        authorization = request.get_header("Authorization")
        self.requests.append((path, authorization))
        payload = json.dumps(self.api[path]).encode()
        answer_headers = self.token_headers if authorization else None
        if authorization is None and path == RUN and self.anonymous:
            answer_headers = self.anonymous.pop(0)
            if isinstance(answer_headers, BaseException):
                raise answer_headers

        class Answer:
            status = 200
            headers = answer_headers

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, limit):
                return payload[:limit]

        return Answer()

    def headers(self):
        return {header for _path, header in self.requests}


def test_the_default_reader_sends_no_credential_even_with_the_variable_set(
    api, monkeypatch
):
    monkeypatch.setenv("AXIOM_ADMISSION_READ_TOKEN", TOKEN)
    world = _HeaderWorld(api, monkeypatch)
    admission = verify_reviewed_pr(SELECTOR)
    assert len(world.requests) == 13 and world.headers() == {None}
    revalidate_admission(admission)
    assert len(world.requests) == 17 and world.headers() == {None}


def test_the_root_provisioner_sends_no_credential(api, monkeypatch, tmp_path):
    """The provisioner loads the exported module by path and reads with its
    default reader: no header, whatever the environment holds."""
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_token_test_provisioner", root / "scripts/provision_verification_supervisor.py"
    )
    provisioner = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, provisioner)
    spec.loader.exec_module(provisioner)
    monkeypatch.setenv("AXIOM_ADMISSION_READ_TOKEN", TOKEN)
    world = _HeaderWorld(api, monkeypatch)
    selector = tmp_path / "selector.json"
    selector.write_text(json.dumps(SELECTOR.__dict__))
    result = provisioner._verify_reviewed_pr_selector(
        root / "src/axiom_encode", selector, "e" * 40
    )
    assert result["workflow_commit"] == "e" * 40
    assert len(world.requests) == 13 and world.headers() == {None}


def test_the_preflight_token_goes_on_every_admission_read(api, monkeypatch):
    world = _HeaderWorld(api, monkeypatch)
    verify_reviewed_pr(SELECTOR, read_token=TOKEN)
    assert len(world.requests) == 13
    assert world.headers() == {f"Bearer {TOKEN}"}


def test_the_preflight_reserve_reads_the_anonymous_budget_once(api, monkeypatch):
    """With a token the reserve is decided by one more read, anonymous, of
    the run object, after the admission passed."""
    world = _HeaderWorld(api, monkeypatch)
    verify_reviewed_pr(
        SELECTOR, read_token=TOKEN, may_wait_for_reset=True, reserve_reads=25
    )
    assert len(world.requests) == 14
    assert {header for _path, header in world.requests[:13]} == {f"Bearer {TOKEN}"}
    assert world.requests[13] == (RUN, None)


def test_a_refused_admission_takes_no_budget_read(api, monkeypatch):
    api[RUN]["head_branch"] = "feature"
    world = _HeaderWorld(api, monkeypatch)
    with pytest.raises(AdmissionError, match="live central main signing run"):
        verify_reviewed_pr(
            SELECTOR, read_token=TOKEN, may_wait_for_reset=True, reserve_reads=25
        )
    assert world.requests == [(RUN, f"Bearer {TOKEN}")]


@pytest.mark.parametrize("empty", [None, ""])
def test_no_token_reads_exactly_as_before(api, monkeypatch, empty):
    world = _HeaderWorld(api, monkeypatch)
    verify_reviewed_pr(SELECTOR, may_wait_for_reset=True, reserve_reads=25)
    before = list(world.requests)
    world.requests.clear()
    verify_reviewed_pr(
        SELECTOR, read_token=empty, may_wait_for_reset=True, reserve_reads=25
    )
    assert world.requests == before and world.headers() == {None}


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "ghs_" + "T" * 30 + " x",
        "ghs_" + "T" * 30 + "\n",
        "T" * 256,
        12345,
        STATELESS_TOKEN + "\n",
        STATELESS_TOKEN + "\r\nX-Other: 1",
        STATELESS_TOKEN + "\x00",
        STATELESS_TOKEN + " x",
        STATELESS_TOKEN + "\u00e9",
        STATELESS_TOKEN.removeprefix("ghs_"),
        "ghp_" + STATELESS_TOKEN.removeprefix("ghs_"),
        "x" + STATELESS_TOKEN,
        "ghs_",
        "ghs_" + "T" * 17 + "." + "T" * 17,
        STATELESS_TOKEN + "=",
        STATELESS_TOKEN + ":",
        "ghs_" + "T" * 2045,
    ],
    ids=[
        "short",
        "space",
        "newline",
        "long",
        "not-text",
        "stateless-newline",
        "stateless-header-injection",
        "stateless-nul",
        "stateless-space",
        "stateless-not-ascii",
        "dots-without-prefix",
        "dots-with-another-prefix",
        "text-before-prefix",
        "prefix-only",
        "stateless-one-short",
        "stateless-equals",
        "stateless-colon",
        "stateless-too-long",
    ],
)
def test_a_value_that_is_not_a_token_is_refused_without_repeating_it(
    api, monkeypatch, bad
):
    world = _HeaderWorld(api, monkeypatch)
    with pytest.raises(AdmissionError) as raised:
        verify_reviewed_pr(SELECTOR, read_token=bad)
    assert str(bad) not in str(raised.value) and world.requests == []
    with pytest.raises(AdmissionError):
        admission_module.github_json_single_read(RUN, token=bad)
    assert world.requests == []


@pytest.mark.parametrize(
    "token",
    [TOKEN, STATELESS_TOKEN, "ghs_" + "T" * 2044],
    ids=["opaque", "stateless", "stateless-longest"],
)
def test_each_github_token_format_is_sent_unchanged(api, monkeypatch, token):
    world = _HeaderWorld(api, monkeypatch)
    verify_reviewed_pr(SELECTOR, read_token=token)
    assert world.headers() == {f"Bearer {token}"}
    world.requests.clear()
    admission_module.github_json_single_read(PR, token=token)
    assert world.requests == [(PR, f"Bearer {token}")]


def test_a_token_needs_the_default_reader(api):
    with pytest.raises(AdmissionError, match="default GitHub reader"):
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__, read_token=TOKEN)


def test_the_single_read_sends_the_token_only_when_given(api, monkeypatch):
    world = _HeaderWorld(api, monkeypatch)
    admission_module.github_json_single_read(PR)
    admission_module.github_json_single_read(PR, token=TOKEN)
    assert world.requests == [(PR, None), (PR, f"Bearer {TOKEN}")]


def test_the_admission_module_never_reads_the_environment():
    source = inspect.getsource(admission_module)
    assert "os.environ" not in source and "getenv" not in source
    assert "\nimport os" not in source


def _budget(remaining, reset_in):
    import time as real_time

    return {
        "X-RateLimit-Remaining": str(remaining),
        "X-RateLimit-Reset": str(int(real_time.time()) + reset_in),
    }


def _waiting_preflight(api, monkeypatch, world_args):
    monkeypatch.setattr(admission_module, "_decision_open", False)
    monkeypatch.setattr(admission_module, "_may_wait_for_reset", False)
    world = _HeaderWorld(api, monkeypatch, **world_args)
    verify_reviewed_pr(
        SELECTOR, read_token=TOKEN, may_wait_for_reset=True, reserve_reads=25
    )
    return world


def _pass(count=1):
    return ([f"Bearer {TOKEN}"] * 13 + [None]) * count


def test_the_reserve_follows_the_anonymous_budget_not_the_token_budget(
    api, monkeypatch
):
    """A full token budget with a low anonymous budget waits for the stated
    reset once, then reads the whole admission again."""
    world = _waiting_preflight(
        api,
        monkeypatch,
        {
            "token_headers": _budget(900, 600),
            "anonymous": [_budget(5, 600), _budget(60, 4200)],
        },
    )
    assert [header for _path, header in world.requests] == _pass(2)
    assert len(world.sleeps) == 1 and 600 <= world.sleeps[0] <= 615


def test_a_low_token_budget_with_a_full_anonymous_budget_does_not_wait(
    api, monkeypatch
):
    world = _waiting_preflight(
        api,
        monkeypatch,
        {"token_headers": _budget(5, 600), "anonymous": [_budget(900, 600)]},
    )
    assert [header for _path, header in world.requests] == _pass(1)
    assert world.sleeps == []


def test_a_used_up_anonymous_budget_on_the_budget_read_restarts_the_admission(
    api, monkeypatch
):
    """The budget read meets the primary limit: the preflight waits for the
    reset and reads all of the admission again, with the token."""
    import email.message
    import io
    import urllib.error

    headers = email.message.Message()
    for name, value in _budget(0, 1200).items():
        headers[name] = value
    limit = urllib.error.HTTPError(
        "https://api.github.com" + RUN,
        403,
        "rate limit exceeded",
        headers,
        io.BytesIO(b'{"message": "API rate limit exceeded"}'),
    )
    world = _waiting_preflight(
        api,
        monkeypatch,
        {"token_headers": _budget(900, 600), "anonymous": [limit, _budget(60, 600)]},
    )
    assert [header for _path, header in world.requests] == _pass(2)
    assert len(world.sleeps) == 1 and 1200 <= world.sleeps[0] <= 1215


# --- The run binding names each failed field; the preflight re-reads a run
# object that is not yet complete, within a bound (#run-binding). ---


@pytest.fixture
def preflight(monkeypatch):
    """A process that has not re-read a run object; sleeps are recorded."""
    sleeps: list[float] = []
    monkeypatch.setattr(admission_module._reset_waits, "run_rereads", 0)
    monkeypatch.setattr(admission_module.time, "sleep", sleeps.append)
    monkeypatch.setattr(admission_module, "_jitter_seconds", lambda: 0.0)
    return sleeps


def _run_reads(api, runs):
    """A fetch whose n-th read of the run answers ``runs[n]`` (the last repeats)."""
    log: list[str] = []

    def fetch(path):
        log.append(path)
        if path == RUN:
            index = min(log.count(RUN), len(runs)) - 1
            return copy.deepcopy(runs[index])
        return api[path]

    return fetch, log


def _with(run, **changes):
    changed = copy.deepcopy(run)
    for name, value in changes.items():
        if value is _ABSENT:
            changed.pop(name, None)
        else:
            changed[name] = value
    return changed


_ABSENT = object()


def test_the_refusal_names_each_failed_field_with_expected_and_observed(api):
    api[RUN]["head_branch"] = "feature"
    api[RUN]["status"] = "completed"
    api[RUN]["triggering_actor"]["login"] = "someone-else"
    with pytest.raises(AdmissionError) as raised:
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    message = str(raised.value)
    assert message.startswith(
        "admission is not bound to the live central main signing run: "
    )
    assert "head_branch expected 'main', observed 'feature'" in message
    assert "status expected 'in_progress', observed 'completed'" in message
    assert (
        "triggering_actor.login expected 'PavelMakarchuk', observed 'someone-else'"
        in message
    )
    assert message.endswith("(run object read 1 time)")
    for passing in ("id ", "event ", "path ", "head_sha "):
        assert passing not in message.split(": ", 1)[1]


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"head_branch": "feature"}, "head_branch expected 'main'"),
        ({"path": ".github/workflows/other.yml"}, "path expected"),
        ({"event": "push"}, "event expected 'workflow_dispatch'"),
        ({"id": 99999}, "id expected '12345', observed 99999"),
        ({"status": "completed"}, "observed 'completed'"),
        ({"status": "cancelled"}, "observed 'cancelled'"),
        ({"status": []}, "status expected 'in_progress', observed []"),
        ({"status": {}}, "status expected 'in_progress', observed {}"),
        ({"status": "IN_PROGRESS"}, "observed 'IN_PROGRESS'"),
        ({"head_sha": "E" * 40}, "head_sha expected 40 lowercase hex"),
        ({"head_sha": int("1" * 40)}, "head_sha expected 40 lowercase hex"),
        ({"triggering_actor": "PavelMakarchuk"}, "triggering_actor expected an object"),
        ({"triggering_actor": []}, "triggering_actor expected an object"),
        (
            {"triggering_actor": {**PAVEL, "login": "someone-else", "type": "User"}},
            "triggering_actor.login expected 'PavelMakarchuk'",
        ),
        # A stale-looking field next to a present mismatch refuses at once too.
        ({"status": "queued", "head_branch": "feature"}, "head_branch expected"),
        ({"triggering_actor": None, "event": "push"}, "event expected"),
    ],
    ids=str,
)
def test_a_present_mismatch_refuses_at_once_even_in_the_preflight(
    api, preflight, changes, named
):
    fetch, log = _run_reads(api, [_with(api[RUN], **changes)])
    with pytest.raises(AdmissionError, match="live central main signing run") as raised:
        verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    assert named in str(raised.value)
    assert log == [RUN] and preflight == []
    assert admission_module._reset_waits.run_rereads == 0


def test_a_stale_then_complete_run_object_passes_in_the_preflight(api, preflight):
    good = api[RUN]
    fetch, log = _run_reads(
        api,
        [
            # A stale read with another head commit: nothing of it is kept.
            _with(good, status="queued", head_sha="a" * 40),
            _with(good, triggering_actor=None, head_sha=_ABSENT),
            good,
        ],
    )
    result = verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    assert result["record"]["base_sha"] == BASE
    assert result["workflow_commit"] == good["head_sha"] == "e" * 40
    assert preflight == [2.0, 4.0]
    # Only the run object is read again, before any other read of the pass.
    assert log[:3] == [RUN, RUN, RUN] and RUN not in log[3:]
    assert admission_module._reset_waits.run_rereads == 2


@pytest.mark.parametrize(
    "stale",
    [
        {"status": "requested"},
        {"status": "pending"},
        {"status": "waiting"},
        {"status": _ABSENT},
        {"id": None},
        {"event": _ABSENT},
        {"path": None},
        {"head_branch": None},
        {"head_sha": None},
        {"triggering_actor": _ABSENT},
        {"triggering_actor": {"id": 110687043, "type": "User"}},
    ],
    ids=str,
)
def test_each_stale_kind_is_read_again_in_the_preflight(api, preflight, stale):
    fetch, log = _run_reads(api, [_with(api[RUN], **stale), api[RUN]])
    verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    assert log.count(RUN) == 2 and preflight == [2.0]


def test_a_run_never_in_progress_refuses_after_the_bound(api, preflight):
    fetch, log = _run_reads(api, [_with(api[RUN], status="queued")])
    with pytest.raises(AdmissionError) as raised:
        verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    message = str(raised.value)
    assert "status expected 'in_progress', observed 'queued'" in message
    assert "(run object read 4 times in this pass" in message
    assert log == [RUN] * 4 and preflight == [2.0, 4.0, 8.0]


def test_the_bound_is_per_process(api, preflight):
    fetch, _log = _run_reads(api, [_with(api[RUN], status="queued")])
    with pytest.raises(AdmissionError):
        verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    fetch, log = _run_reads(api, [_with(api[RUN], status="queued"), api[RUN]])
    with pytest.raises(
        AdmissionError,
        match=r"read 1 time in this pass; re-reads used in this process: 3 of 3\)",
    ):
        verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    assert log == [RUN] and preflight == [2.0, 4.0, 8.0]


def test_only_the_preflight_reads_a_stale_run_object_again(api, preflight):
    fetch, log = _run_reads(api, [_with(api[RUN], status="queued"), api[RUN]])
    with pytest.raises(
        AdmissionError, match=r"observed 'queued' \(run object read 1 time\)$"
    ):
        verify_reviewed_pr(SELECTOR, fetch=fetch)
    assert log == [RUN] and preflight == []


def test_the_rereads_stay_well_under_a_minute():
    assert admission_module._RUN_REREAD_MAX_READS == 3
    worst = sum(
        admission_module._RETRY_BASE_BACKOFF_SECONDS * 2**n
        + admission_module._RETRY_MAX_JITTER_SECONDS
        for n in range(admission_module._RUN_REREAD_MAX_READS)
    )
    assert worst == 17.0


def test_observed_values_are_log_safe_and_short(api):
    api[RUN]["head_branch"] = "x\x1b[31m" + "y" * 200
    with pytest.raises(AdmissionError) as raised:
        verify_reviewed_pr(SELECTOR, fetch=api.__getitem__)
    message = str(raised.value)
    assert "\x1b" not in message
    observed = message.split("head_branch expected 'main', observed ", 1)[1]
    assert len(observed.split(" (run object", 1)[0]) == 80


def _limit_error(path):
    """A primary-limit answer whose reset is far beyond every bound."""
    import email.message
    import io
    import time as real_time
    import urllib.error

    headers = email.message.Message()
    headers["X-RateLimit-Limit"] = "60"
    headers["X-RateLimit-Remaining"] = "0"
    headers["X-RateLimit-Reset"] = str(int(real_time.time()) + 27 * 60 + 4000)
    return urllib.error.HTTPError(
        "https://api.github.com" + path,
        403,
        "rate limit exceeded",
        headers,
        io.BytesIO(b'{"message": "API rate limit exceeded for 203.0.113.7."}'),
    )


@pytest.mark.parametrize("preflight_mode", [True, False], ids=["preflight", "other"])
def test_a_rate_limit_answer_is_never_reported_as_not_bound(
    api, preflight, monkeypatch, capsys, preflight_mode
):
    """A used-up anonymous budget on the run read fails as an HTTP 403, with
    its rate-limit log line; it is never an admission refusal of the run."""
    import urllib.error

    opened = []

    class Opener:
        def open(self, request, timeout):
            opened.append(request.full_url)
            raise _limit_error(request.full_url.removeprefix("https://api.github.com"))

    monkeypatch.setattr(
        admission_module.urllib.request, "build_opener", lambda *a: Opener()
    )
    monkeypatch.setattr(admission_module._reset_waits, "started", 0)
    monkeypatch.setattr(admission_module._reset_waits, "thread", None)
    with pytest.raises(urllib.error.HTTPError) as raised:
        verify_reviewed_pr(SELECTOR, may_wait_for_reset=preflight_mode)
    assert not isinstance(raised.value, AdmissionError)
    assert raised.value.code == 403
    assert opened == ["https://api.github.com" + RUN]
    err = capsys.readouterr().err
    assert "HTTP 403 for " + RUN in err and "x-ratelimit-remaining=0" in err
    assert "not bound" not in err and preflight == []


def test_a_reread_must_fit_the_process_short_sleep_bound(api, preflight, monkeypatch):
    """Re-reads share the 900 seconds of short sleeps with the retries."""
    monkeypatch.setattr(admission_module._reset_waits, "waited", 899.0)
    fetch, log = _run_reads(api, [_with(api[RUN], status="queued"), api[RUN]])
    with pytest.raises(AdmissionError, match="observed 'queued'"):
        verify_reviewed_pr(SELECTOR, fetch=fetch, may_wait_for_reset=True)
    assert log == [RUN] and preflight == []
    # Started re-reads count high against the bound of the short retries too.
    monkeypatch.setattr(admission_module._reset_waits, "waited", 0.0)
    monkeypatch.setattr(admission_module._reset_waits, "run_rereads", 2)
    assert admission_module._short_sleep_seconds() == 2.0 + 1.0 + 4.0 + 1.0


def test_the_preflight_rereads_a_stale_run_object_with_its_token(
    api, monkeypatch, preflight
):
    """A preflight that reads with the job's token re-reads a run object that
    is not yet in progress with the same token; only its budget read is
    anonymous."""
    stale = copy.deepcopy(api[RUN])
    stale["status"] = "queued"
    answers = [stale]

    class Api(dict):
        def __getitem__(self, path):
            if path == RUN and answers:
                return answers.pop(0)
            return dict.__getitem__(self, path)

    world = _HeaderWorld(Api(api), monkeypatch)
    monkeypatch.setattr(admission_module.time, "sleep", preflight.append)
    verify_reviewed_pr(
        SELECTOR, read_token=TOKEN, may_wait_for_reset=True, reserve_reads=25
    )
    assert preflight == [2.0]
    assert world.requests[:2] == [(RUN, f"Bearer {TOKEN}")] * 2
    assert len(world.requests) == 15 and world.requests[-1] == (RUN, None)
    assert {header for _path, header in world.requests[:14]} == {f"Bearer {TOKEN}"}
